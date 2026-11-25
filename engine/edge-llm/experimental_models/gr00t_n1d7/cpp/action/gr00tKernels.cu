#include "action/gr00tKernels.h"

namespace anet_edge_llm
{
namespace gr00t
{

namespace
{

__global__ void eulerUpdateKernel(float* trajectory, float const* velocity, float dt, int32_t count)
{
    int32_t const index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
    {
        return;
    }
    trajectory[index] += dt * velocity[index];
}

} // namespace

void launchEulerUpdate(float* trajectory, float const* velocity, float dt, int32_t count, cudaStream_t stream)
{
    if (count <= 0)
    {
        return;
    }
    constexpr int32_t kBlock = 256;
    int32_t const grid = (count + kBlock - 1) / kBlock;
    eulerUpdateKernel<<<grid, kBlock, 0, stream>>>(trajectory, velocity, dt, count);
}

} // namespace gr00t
} // namespace anet_edge_llm
