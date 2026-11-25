#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace anet_edge_llm::safety
{

inline constexpr int32_t kRgbChannels{3};
inline constexpr unsigned kRgbResizeBlockWidth{16};
inline constexpr unsigned kRgbResizeBlockHeight{16};

struct RgbNormalization
{
    float scale{1.0F};
    float mean[kRgbChannels]{};
    float deviation[kRgbChannels]{1.0F, 1.0F, 1.0F};
    float coordinateOffset{0.5F};
};

cudaError_t launchResizeNormalizeRgb8(uint8_t const* source, int32_t width, int32_t height, int32_t rowStride,
    int32_t outputWidth, int32_t outputHeight, RgbNormalization normalization, half* output,
    cudaStream_t stream) noexcept;

} // namespace anet_edge_llm::safety
