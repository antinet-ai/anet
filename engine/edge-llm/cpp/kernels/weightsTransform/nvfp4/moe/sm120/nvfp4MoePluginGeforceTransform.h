#pragma once

#include "kernels/weightsTransform/nvfp4/moe/common/nvfp4MoeScaleTransform.h"
#include "kernels/weightsTransform/nvfp4/moe/common/nvfp4MoeWeightTransform.h"

namespace anet_edge_llm
{
namespace kernel
{

inline cudaError_t launchNvfp4MoePluginGeforceFc1WeightTransform(uint8_t const* const* upSources,
    uint8_t const* const* gateSources, int32_t count, uint8_t* output, int32_t I, int32_t K, int32_t elementBytes,
    cudaStream_t stream)
{
    return launchNvfp4MoeFc1WeightTransformSourceBatch(
        upSources, gateSources, count, output, I, K, elementBytes, Nvfp4MoeFc1Layout::kConcatenated, stream);
}

inline cudaError_t launchNvfp4MoePluginGeforceScaleTransform(uint8_t const* const* firstSources,
    uint8_t const* const* secondSources, int32_t count, int8_t* output, int32_t rows, int32_t Ksf, cudaStream_t stream)
{
    return launchNvfp4MoeScaleTransformSourceBatch(
        firstSources, secondSources, count, output, rows, Ksf, Nvfp4MoeFc1Layout::kConcatenated, stream);
}

} // namespace kernel
} // namespace anet_edge_llm
