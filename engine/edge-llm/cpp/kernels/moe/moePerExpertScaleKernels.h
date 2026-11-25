#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace anet_edge_llm
{
namespace kernel
{

/// @brief Apply per-expert multiplicative scale to top-k routing weights.
///
/// After the MoE router selects top-k experts and renormalizes their weights,
/// this kernel applies a learned per-expert scale factor:
///   @code topkWeights[i] *= perExpertScale[topkIds[i]] @endcode
/// for all @p i in [0, numTokens * topK).
///
/// @param[in,out] topkWeights  Flat array of renormalized routing weights,
///                             shape [numTokens * topK]. Modified in-place.
/// @param[in]     topkIds      Expert indices for each slot, shape [numTokens * topK].
///                             Each value must be in [0, numExperts).
/// @param[in]     perExpertScale  Per-expert scale factors, shape [numExperts].
/// @param[in]     numTokens    Number of tokens (batch dimension).
/// @param[in]     topK         Number of selected experts per token.
/// @param[in]     stream       CUDA stream for asynchronous execution.
void applyPerExpertScale(float* topkWeights, int32_t const* topkIds, float const* perExpertScale, int32_t numTokens,
    int32_t topK, cudaStream_t stream);

} // namespace kernel
} // namespace anet_edge_llm
