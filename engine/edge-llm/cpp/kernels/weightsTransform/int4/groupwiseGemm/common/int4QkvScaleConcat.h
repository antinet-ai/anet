#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace anet_edge_llm
{
namespace kernel
{

//! Concatenate Q/K/V GPTQ scales into ``[G,Nq+Nk+Nv]``.
cudaError_t launchGptqInt4QkvScaleConcat(void const* qScalesGN, int32_t qWidth, void const* kScalesGN, int32_t kWidth,
    void const* vScalesGN, int32_t vWidth, int32_t numGroups, void* output, cudaStream_t stream);

} // namespace kernel
} // namespace anet_edge_llm
