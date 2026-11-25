#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace anet_edge_llm
{
namespace kernel
{

//! \brief Dtype-agnostic row gather: dst[r, :] = src[rowIndices[r], :].
//!
//! Rows are treated as opaque byte spans of length rowBytes. dst and src must not overlap
//! (gather out-of-place into a scratch buffer, then copy back if compaction in place is
//! desired). Uses 16-byte vectorized copies when rowBytes and both pointers are 16-byte
//! aligned, byte copies otherwise.
//!
//! \param[out] dst Destination base pointer (device), at least numRows * rowBytes bytes
//! \param[in] src Source base pointer (device)
//! \param[in] rowIndices Device INT32 array of source row indices, length numRows
//! \param[in] numRows Number of rows to gather
//! \param[in] rowBytes Size of one row in bytes
//! \param[in] stream CUDA stream for execution
void gatherRows(
    void* dst, void const* src, int32_t const* rowIndices, int64_t numRows, int64_t rowBytes, cudaStream_t stream);

} // namespace kernel
} // namespace anet_edge_llm
