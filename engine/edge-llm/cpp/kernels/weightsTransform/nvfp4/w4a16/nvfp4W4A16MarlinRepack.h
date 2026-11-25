#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace anet_edge_llm
{
namespace kernel
{

cudaError_t launchNvfp4W4A16MarlinRepackSourceBatch(uint8_t const* const* firstWeights,
    uint8_t const* const* secondWeights, int32_t* marlinOutput, int32_t count, int32_t sourceN, int32_t sourceK,
    int32_t outputN, int32_t outputK, cudaStream_t stream);

cudaError_t launchNvfp4W4A16ScaleRepack(uint8_t const* const* firstSources, uint8_t const* const* secondSources,
    int8_t* marlinOutput, int32_t count, int32_t sourceN, int32_t sourceGroups, int32_t outputN, int32_t outputGroups,
    cudaStream_t stream);

} // namespace kernel
} // namespace anet_edge_llm
