#pragma once

#include "runtime/config/llmEngineConfig.h"

#include <cstdint>
#include <string>
#include <vector>

namespace anet_edge_llm
{
namespace rt
{

//! The kinds of phase-aware layers whose plugins decide phase-8 support, in the order a gap reports them.
enum class CompactLayerKind : int32_t
{
    kAttention,
    kQsaAttention,
    kGatedDeltaNet,
    kMamba2Ssd,
    kCausalConv1d,
    kNgramConv,
};

//! A layer kind of an engine that cannot run phase 8, and why.
struct CompactLayerGap
{
    CompactLayerKind kind;
    std::string reason;
};

//! @brief The layer kinds of @p config that cannot execute compact (phase-8) steps on SM @p sm, in kind order.
//!
//! Each kind present in the engine is checked with the predicate its plugin applies when it reserves the phase-8
//! workspace and accepts a phase-8 enqueue (kernels/compactPhase/compactPhaseSupport.h), fed with the layer shapes
//! the engine config records. The reason names the shape, why it has no phase-8 path, and the SMs that have one.
//!
//! Inputs the config does not record are taken from what the export paths produce: no attention layer is a tree,
//! vision-block or attention-sink layer (speculative and vision-block deployments are refused before this check;
//! sinks are only exported for DSpark drafts), and a KV-shared bounded-SWA-capable layer receives the donor's
//! current K/V. A sliding-window layer that is not bounded-SWA-capable is checked as a causal one; the kernel
//! predicates accept the two masks alike.
std::vector<CompactLayerGap> compactLayerGaps(LLMEngineConfig const& config, int32_t sm);

//! @brief Why the layers of @p config cannot all execute compact (phase-8) steps on SM @p sm, or empty when they can:
//! every compactLayerGaps() entry, as one sentence naming the SM.
std::string compactExecutionGap(LLMEngineConfig const& config, int32_t sm);

} // namespace rt
} // namespace anet_edge_llm
