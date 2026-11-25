#pragma once

#include "common/tensor.h"

#include <cstdint>
#include <vector>

namespace anet_edge_llm
{
namespace kernel
{

enum class Activation : int32_t
{
    kIdentity = 0,
    kRelu2 = 1,
    kSwiglu = 2,
};

/// CPU-side layout result. Populated by the test-only CPU reference builder.
struct MoELayout
{
    rt::Tensor tileIdxToGroupIdx;        // [maxTiles], INT32, GPU
    rt::Tensor tileIdxToMnLimit;         // [maxTiles], INT32, GPU
    rt::Tensor permutedIdxToExpandedIdx; // [maxMPadded], INT32, GPU
    rt::Tensor numNonExitingTiles;       // [1], INT32, GPU
    int32_t numTiles{};
    int32_t mPadded{};

    std::vector<int32_t> tileIdxToGroupIdxHost;
    std::vector<int32_t> tileIdxToMnLimitHost;
};

/// Pre-allocated GPU buffers for the layout builder kernel.
/// maxTiles = tileIdxToGroupIdx.getShape()[0],
/// maxMPadded = permutedIdxToExpandedIdx.getShape()[0].
struct MoELayoutBuffers
{
    rt::Tensor tileIdxToGroupIdx;        // [maxTiles], INT32, GPU
    rt::Tensor tileIdxToMnLimit;         // [maxTiles], INT32, GPU
    rt::Tensor permutedIdxToExpandedIdx; // [maxMPadded], INT32, GPU
    rt::Tensor numNonExitingTiles;       // [1], INT32, GPU
};

} // namespace kernel
} // namespace anet_edge_llm
