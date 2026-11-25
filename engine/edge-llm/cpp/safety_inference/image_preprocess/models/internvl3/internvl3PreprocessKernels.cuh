#pragma once

#include "internvlImagePlan.h"
#include "safety_inference/image_preprocess/rgbResizeNormalizeKernels.cuh"

#include <cuda_fp16.h>

namespace anet_edge_llm::safety
{

cudaError_t launchInternVLPreprocess(uint8_t const* source, int32_t width, int32_t height, int32_t rowStride,
    InternVLTilePlan const& plan, RgbNormalization normalization, half* scratch, half* destination,
    cudaStream_t stream) noexcept;

} // namespace anet_edge_llm::safety
