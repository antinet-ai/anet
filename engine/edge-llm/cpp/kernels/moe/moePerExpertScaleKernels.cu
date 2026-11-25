#include "kernels/moe/moePerExpertScaleKernels.h"

namespace anet_edge_llm
{
namespace kernel
{

__global__ void applyPerExpertScaleKernel(
    float* topkWeights, int32_t const* topkIds, float const* perExpertScale, int32_t count)
{
    int32_t const idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count)
    {
        topkWeights[idx] *= perExpertScale[topkIds[idx]];
    }
}

void applyPerExpertScale(float* topkWeights, int32_t const* topkIds, float const* perExpertScale, int32_t numTokens,
    int32_t topK, cudaStream_t stream)
{
    int32_t const count = numTokens * topK;
    int32_t const threads = 256;
    int32_t const blocks = (count + threads - 1) / threads;
    applyPerExpertScaleKernel<<<blocks, threads, 0, stream>>>(topkWeights, topkIds, perExpertScale, count);
}

} // namespace kernel
} // namespace anet_edge_llm
