#include "fp16EmbeddingKernels.cuh"

#include <cuda_runtime_api.h>
#include <limits>

namespace anet_edge_llm::safety
{
namespace
{
constexpr unsigned kMaximumGridY{65535U};
}

cudaError_t launchFp16EmbeddingLookup(int32_t const* tokenIds, std::size_t tokenCount, half const* table,
    int32_t vocabularySize, int32_t hiddenSize, half* output, cudaStream_t stream) noexcept
{
    if (tokenIds == nullptr || tokenCount == 0 || table == nullptr || vocabularySize <= 0 || hiddenSize <= 0
        || output == nullptr || stream == nullptr)
    {
        return cudaErrorInvalidValue;
    }
    unsigned const columnBlocks
        = (static_cast<unsigned>(hiddenSize) + kFp16EmbeddingThreads - 1) / kFp16EmbeddingThreads;
    if (tokenCount > std::numeric_limits<unsigned>::max() || columnBlocks > kMaximumGridY)
    {
        return cudaErrorInvalidValue;
    }
    dim3 const grid{static_cast<unsigned>(tokenCount), columnBlocks, 1};
    fp16EmbeddingLookup<<<grid, kFp16EmbeddingThreads, 0, stream>>>(
        tokenIds, tokenCount, table, vocabularySize, hiddenSize, output);
    return cudaPeekAtLastError();
}

} // namespace anet_edge_llm::safety
