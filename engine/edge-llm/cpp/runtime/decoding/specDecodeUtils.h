#pragma once

#include "common/executionPhase.h"
#include "common/tensor.h"

#include <optional>

namespace anet_edge_llm::rt
{
struct SpecDecodeConfig;
struct DecodingRuntimeContext;
struct DecodingInferenceContext;

//! Borrowed root-inclusive candidates and metadata for one target verification.
struct SpecVerifyInputs
{
    Tensor const& tokenIds;
    Tensor const* executionValidTokenCounts;
    Tensor const* parentIds;
    Tensor const* depths;
    int32_t requestCount;
    int32_t tokensPerRequest;
    int32_t maxPathLength;
    SpecVerifyLayout layout;
    bool metadataReady{false};
    //! INT8 flags at the verify stride, 1 on a grafted forced token; null when the round grafted none.
    Tensor const* forcedFlags{nullptr};
};

//! Borrowed accepted tokens; row indices address the verification stride.
struct SpecAcceptResult
{
    Tensor const& tokenIds;
    Tensor const& emittedTokenCounts;
    Tensor const* acceptedRowIndices;
    int32_t outputStride;
};

struct GreedyAcceptInputs
{
    SpecVerifyInputs verify;
    Tensor const& targetTokenIds;
    Tensor const* acceptValidTokenCounts;
    //! Per-candidate INT8 flags at the verify stride; a flagged child is accepted in place of the prediction.
    Tensor const* forcedFlags{nullptr};
};

struct DenseProbabilityAcceptInputs
{
    Tensor const& targetProbabilities;
    Tensor const& draftProbabilities;
    Tensor const& proposalTokenIds;
    Tensor const& proposalLengths;
    Tensor const& uniforms;
    int32_t batchSize;
    int32_t draftStride;
    int32_t verifyProposalLen;
    int32_t vocabSize;
};
struct SparseProbabilityAcceptInputs
{
    Tensor const& targetProbabilities;
    Tensor const& targetSupportIds;
    Tensor const& draftProbabilities;
    Tensor const& draftSupportIds;
    Tensor const& proposalTokenIds;
    Tensor const& proposalLengths;
    Tensor const& uniforms;
    Tensor const* maxAcceptLengths;
};
struct DenseTargetSparseDraftAcceptInputs
{
    Tensor const& targetProbabilities;
    Tensor const& draftProbabilities;
    Tensor const& draftSupportIds;
    Tensor const& proposalTokenIds;
    Tensor const& proposalLengths;
    Tensor const& uniforms;
    Tensor const* maxAcceptLengths;
};
namespace spec_decode
{
void accept(GreedyAcceptInputs const& inputs, Tensor& ids, Tensor& counts, Tensor* rows, cudaStream_t stream,
    int32_t forcedAcceptanceLength = -1);
void accept(DenseProbabilityAcceptInputs const& inputs, Tensor& ids, Tensor& counts, cudaStream_t stream,
    int32_t forcedAcceptanceLength = -1);
void accept(SparseProbabilityAcceptInputs const& inputs, Tensor& ids, Tensor& counts, Tensor* rows, cudaStream_t stream,
    int32_t forcedAcceptanceLength = -1);
void accept(DenseTargetSparseDraftAcceptInputs const& inputs, Tensor& ids, Tensor& counts, Tensor* rows,
    cudaStream_t stream, int32_t forcedAcceptanceLength = -1);

//! Commit a clamped prefix or indexed path according to the resolved verification layout.
//! Hidden rows retain verifyTokenCount stride for chains and are packed to outputStride for trees.
//! @param layout The layout the path was accepted in; the deployment's when absent. A round that grafted forced
//!               tokens is indexed even on a chain deployment.
void commitAcceptedTargetPath(DecodingRuntimeContext& runtime, DecodingInferenceContext const& context,
    SpecAcceptResult const& accepted, int32_t verifyTokenCount, std::optional<SpecVerifyLayout> layout = std::nullopt);

//! Validate host-visible shape, device, dtype and configured capacity before enqueue.
void validateSpecVerifyInputs(SpecVerifyInputs const& inputs, SpecDecodeConfig const& config);

//! Prepare existing target bindings without executing the target or committing state.
void prepareTargetVerifyInputs(SpecVerifyInputs const& inputs, DecodingRuntimeContext& runtime,
    DecodingInferenceContext const& context, int32_t targetKvCacheIndex);
} // namespace spec_decode
} // namespace anet_edge_llm::rt
