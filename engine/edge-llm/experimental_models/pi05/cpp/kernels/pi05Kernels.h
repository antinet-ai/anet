#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace anet_edge_llm
{
namespace pi05
{

//! \brief Device-side flow-matching Euler update: x += dt * v, and stage the
//! next timestep scalar in the same launch.
//! \param x Current trajectory, FLOAT32 [count].
//! \param v Velocity from the action engine, FLOAT32 [count].
//! \param timestep Device scalar the next enqueue reads, FLOAT32 [batch]; null
//!        when the modulation is hoisted and the graph has no timestep input.
void launchEulerStep(float* x, float const* v, float dt, int64_t count, float* timestep, float nextT, int32_t batch,
    cudaStream_t stream);

} // namespace pi05
} // namespace anet_edge_llm
