#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace anet_edge_llm::safety
{

cudaError_t launchFp16EmbeddingLookup(int32_t const* tokenIds, std::size_t tokenCount, half const* table,
    int32_t vocabularySize, int32_t hiddenSize, half* output, cudaStream_t stream) noexcept;

} // namespace anet_edge_llm::safety
