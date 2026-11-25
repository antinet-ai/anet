/*
 * This file contains code derived from FlashInfer (https://github.com/flashinfer-ai/flashinfer)
 * Copyright 2023-2026 FlashInfer community (https://flashinfer.ai/)
 * Licensed under the Apache License, Version 2.0.
 *
 * Modifications by NVIDIA:
 * - Extracted selective state update kernel interface for AnetEdgeLlm integration
 * - Added explicit stride parameters for non-contiguous/padded memory layouts
 * - Renamed namespace from flashinfer::mamba to mamba_ssm
 */

#pragma once

#include "common/tensor.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace mamba_ssm
{

/*!
 * \brief Launch the decode selective state update kernel (seq_len == 1).
 *
 * Computes:
 *   new_state = state * exp(A * dt) + B * dt * x
 *   output    = sum_i(new_state_i * C_i) + D * x
 *   if z is present: output *= silu(z)
 *
 * x:       [batch, nheads, dim]
 * A:       [nheads], FP32
 * B, C:    [batch, ngroups, dstate]
 * dt:      [batch, nheads]
 * dt_bias: [nheads] (optional)
 * D:       [nheads] (optional skip connection)
 * z:       same shape as x (optional SiLU gate)
 * state:   [batch, nheads, dim, dstate], updated in-place
 * output:  [batch, nheads, dim]
 */
void invokeSelectiveStateUpdate(anet_edge_llm::rt::Tensor const& x, anet_edge_llm::rt::Tensor const& A,
    anet_edge_llm::rt::Tensor const& B, anet_edge_llm::rt::Tensor const& C, anet_edge_llm::rt::Tensor const& dt,
    anet_edge_llm::rt::OptionalInputTensor dt_bias, anet_edge_llm::rt::OptionalInputTensor D,
    anet_edge_llm::rt::OptionalInputTensor z, anet_edge_llm::rt::Tensor& state, anet_edge_llm::rt::Tensor& output,
    bool dt_softplus, anet_edge_llm::rt::OptionalInputTensor stateIndices, cudaStream_t stream);

/*!
 * \brief Launch the prefill selective state update kernel (seq_len > 1).
 *
 * Processes all seq_len tokens in a single kernel launch. x must be 4D:
 * [batch, seq_len, nheads, dim].
 *
 * When the replay stash (``replayDA``/``replayU``/``replayB``/``replayDT``) is provided (MTP spec-verify), the
 * kernel leaves the committed ``state`` read-only and instead stashes the minimal per-token replay
 * inputs — dA/dt [batch, seq_len, nheads], x [batch, seq_len, nheads, dim], and B [batch, seq_len,
 * ngroups, dstate] — so the runtime can reconstruct the accepted state after verification
 * via ``invokeMambaReplayReconstruct``.
 */
void invokeSelectiveStateUpdatePrefill(anet_edge_llm::rt::Tensor const& x, anet_edge_llm::rt::Tensor const& A,
    anet_edge_llm::rt::Tensor const& B, anet_edge_llm::rt::Tensor const& C, anet_edge_llm::rt::Tensor const& dt,
    anet_edge_llm::rt::OptionalInputTensor dt_bias, anet_edge_llm::rt::OptionalInputTensor D,
    anet_edge_llm::rt::OptionalInputTensor z, anet_edge_llm::rt::Tensor& state, anet_edge_llm::rt::Tensor& output,
    bool dt_softplus, anet_edge_llm::rt::OptionalInputTensor contextLengths,
    anet_edge_llm::rt::OptionalInputTensor stateIndices, anet_edge_llm::rt::OptionalOutputTensor replayDA,
    anet_edge_llm::rt::OptionalOutputTensor replayU, anet_edge_llm::rt::OptionalOutputTensor replayB,
    anet_edge_llm::rt::OptionalOutputTensor replayDT, cudaStream_t stream);

/*!
 * \brief Evaluate Mamba SSM states independently along every DDTree ancestor path.
 *
 * The committed state stays read-only. For each verify node, the kernel walks
 * ``treeParentIds`` from that node to the root, replays the recurrence in root-to-node order,
 * emits that node's output, and stores its dA/x/B/dt tuple for accepted-path commit.
 * Tree paths are limited to the shared speculative verify budget of 128 nodes.
 */
void invokeSelectiveStateUpdateDDTree(anet_edge_llm::rt::Tensor const& x, anet_edge_llm::rt::Tensor const& A,
    anet_edge_llm::rt::Tensor const& B, anet_edge_llm::rt::Tensor const& C, anet_edge_llm::rt::Tensor const& dt,
    anet_edge_llm::rt::OptionalInputTensor dtBias, anet_edge_llm::rt::OptionalInputTensor D, anet_edge_llm::rt::Tensor& state,
    anet_edge_llm::rt::Tensor& output, anet_edge_llm::rt::Tensor const& treeParentIds,
    anet_edge_llm::rt::Tensor const& treeDepths, bool dtSoftplus, anet_edge_llm::rt::OptionalInputTensor stateIndices,
    anet_edge_llm::rt::Tensor& replayDA, anet_edge_llm::rt::Tensor& replayU, anet_edge_llm::rt::Tensor& replayB,
    anet_edge_llm::rt::Tensor& replayDT, cudaStream_t stream);

/*!
 * \brief Gather/scatter active Mamba state rows for kernels that require contiguous batch state.
 *
 * The resident pool and active state tensors have identical trailing dimensions. ``stateIndices``
 * maps each active execution row to its resident pool row.
 */
void invokeMambaStateGather(anet_edge_llm::rt::Tensor const& residentState, anet_edge_llm::rt::Tensor& activeState,
    anet_edge_llm::rt::Tensor const& stateIndices, cudaStream_t stream);

void invokeMambaStateScatter(anet_edge_llm::rt::Tensor const& activeState, anet_edge_llm::rt::Tensor& residentState,
    anet_edge_llm::rt::Tensor const& stateIndices, cudaStream_t stream);

//! Device-resident pointers for one layer's persistent recurrent and convolution states.
struct MambaStateLayerInfo
{
    void* recurrentState;
    void* convState;
};

//! Clear one resident slot, or every slot when @p slot is -1, across all Mamba layers in one launch.
void invokeMambaStateClear(MambaStateLayerInfo const* deviceLayerInfos, int32_t numLayers, int32_t residentRows,
    int32_t slot, int64_t recurrentRowBytes, int64_t convRowBytes, cudaStream_t stream);

/*!
 * \brief Reconstruct the committed recurrent state after MTP acceptance (replay).
 *
 * Re-runs the SSD recurrence over the first ``acceptedLengths[b]`` tokens of the
 * replay stash produced by the prefill kernel, in place on the read-only committed ``state``. A batch
 * whose accepted count is 0 is left untouched.
 *
 * state:           [residentRows, nheads, dim, dstate], updated in-place (half or float)
 * replayDA:        [activeBatch, seq_len, nheads] FP32
 * replayU:         [activeBatch, seq_len, nheads, dim] FP32 (stores the unscaled x input)
 * replayB:         [activeBatch, seq_len, ngroups, dstate] FP32
 * replayDT:        [activeBatch, seq_len, nheads] FP32
 * acceptedLengths: [activeBatch] INT32 — accepted draft-token count per sequence
 * stateIndices:    [activeBatch] INT32 — active row to resident state row mapping
 * activeBatchSize: number of active sequences; padded batches beyond it are left
 *                  untouched (the state pools are sized to maxBatch, so the loop
 *                  must be bounded by activeBatchSize to avoid reading past
 *                  acceptedLengths).
 */
struct MambaReplayLayerInfo
{
    void* stateDst;
    void const* replayDa;
    void const* replayU;
    void const* replayB;
    void const* replayDt;
};

void invokeMambaReplayReconstructBatched(MambaReplayLayerInfo const* deviceLayerInfos, int32_t numLayers,
    anet_edge_llm::rt::Tensor const& state, anet_edge_llm::rt::Tensor const& replayU,
    anet_edge_llm::rt::Tensor const& replayB, anet_edge_llm::rt::Tensor const& replayDT,
    anet_edge_llm::rt::Tensor const& acceptedLengths, anet_edge_llm::rt::Tensor const& stateIndices,
    int32_t activeBatchSize, cudaStream_t stream, anet_edge_llm::rt::Tensor const* acceptedNodeIds = nullptr,
    int32_t maxAcceptLen = 0);

} // namespace mamba_ssm
