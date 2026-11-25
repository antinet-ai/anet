#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace anet_edge_llm
{
namespace kernel
{

//! Build the stable GPTQ activation permutation that groups source channels by
//! ``g_idx`` while preserving source-channel order within each group.
cudaError_t launchGptqActivationPermutation(int32_t const* groupIndex, int32_t* permutation, int32_t K,
    int32_t numGroups, int32_t groupSize, cudaStream_t stream);

} // namespace kernel
} // namespace anet_edge_llm
