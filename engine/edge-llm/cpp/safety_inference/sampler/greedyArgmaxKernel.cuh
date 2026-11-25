#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <limits>

namespace anet_edge_llm::safety
{

struct ArgmaxPair
{
    float value{-std::numeric_limits<float>::infinity()};
    int32_t index{-1};
    int32_t valid{0};
};

cudaError_t launchGreedyArgmax(
    float const* logits, int32_t vocabularySize, ArgmaxPair* result, cudaStream_t stream) noexcept;

} // namespace anet_edge_llm::safety
