#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace anet_edge_llm
{
namespace gr00t
{

//! Flow-matching Euler update ``x += dt * v`` over ``count`` elements, on the device.
void launchEulerUpdate(float* trajectory, float const* velocity, float dt, int32_t count, cudaStream_t stream);

} // namespace gr00t
} // namespace anet_edge_llm
