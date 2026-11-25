#pragma once

#include "common/dataType.h"
#include <cstdint>
#include <cuda_runtime_api.h>

namespace anet_edge_llm
{
namespace kernel
{
//! Scatter packed rows into reserved pool slots. Caller guarantees distinct, valid destination slots.
cudaError_t launchPleScatter(void const* rows, int32_t const* slots, void* pool, int64_t rowCount, int64_t rowBytes,
    cudaStream_t stream) noexcept;

//! Convert selected source rows to FP16, then scale and scatter into distinct reserved slots.
cudaError_t launchPleScatterConvert(void const* rows, int32_t const* slots, void* pool, int64_t rowCount,
    int64_t rowWidth, anet_edge_llm::DataType sourceType, float scale, cudaStream_t stream) noexcept;

//! Convert contiguous source rows to FP16, then scale into a contiguous destination.
cudaError_t launchPleConvert(void const* rows, void* output, int64_t rowCount, int64_t rowWidth,
    anet_edge_llm::DataType sourceType, float scale, cudaStream_t stream) noexcept;

} // namespace kernel
} // namespace anet_edge_llm
