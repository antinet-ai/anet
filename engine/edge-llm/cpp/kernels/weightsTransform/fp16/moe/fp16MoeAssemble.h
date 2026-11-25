#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace anet_edge_llm
{
namespace kernel
{

enum class Fp16MoeSourceType : int32_t
{
    kFp16,
    kBf16,
    kFp32,
};

//! Cast and stack checkpoint matrices directly into an FP16 MoE buffer.
//! When secondSources is non-null, each source pair is emitted in the
//! Fp16MoePlugin's fixed 64-row up/gate interleave.
cudaError_t launchFp16MoeSourceBatch(uint8_t const* const* firstSources, uint8_t const* const* secondSources,
    int32_t count, void* output, int32_t sourceRows, int32_t sourceColumns, int32_t outputRows, int32_t outputColumns,
    Fp16MoeSourceType sourceType, cudaStream_t stream);

} // namespace kernel
} // namespace anet_edge_llm
