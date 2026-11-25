#pragma once

#include "fp16Embedding.h"

#include <cuda_runtime.h>

namespace anet_edge_llm::safety
{

inline constexpr int32_t kFp16EmbeddingThreads{256};

__global__ void fp16EmbeddingLookup(int32_t const* tokenIds, std::size_t tokenCount, half const* table,
    int32_t vocabularySize, int32_t hiddenSize, half* output)
{
    std::size_t const row = blockIdx.x;
    int32_t const column = static_cast<int32_t>(blockIdx.y * blockDim.x + threadIdx.x);
    if (row >= tokenCount || column >= hiddenSize)
    {
        return;
    }
    int32_t const token = tokenIds[row];
    if (token >= 0 && token < vocabularySize)
    {
        std::size_t const outputIndex = row * static_cast<std::size_t>(hiddenSize) + column;
        output[outputIndex] = table[static_cast<std::size_t>(token) * hiddenSize + column];
    }
}

} // namespace anet_edge_llm::safety
