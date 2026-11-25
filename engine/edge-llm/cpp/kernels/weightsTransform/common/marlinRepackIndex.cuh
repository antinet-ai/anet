#pragma once

#include <cstdint>

namespace anet_edge_llm
{
namespace kernel
{
namespace marlin_repack
{

__host__ __device__ constexpr int32_t packIndex(int32_t index)
{
    return 2 * (index % 4) + index / 4;
}

__host__ __device__ constexpr int32_t outputIndex(int32_t slot)
{
    return 4 * (slot % 32) + slot / 32;
}

__host__ __device__ constexpr int32_t rowIndex(int32_t slot, int32_t packedColumn)
{
    return 2 * (slot % 4) + (packedColumn % 2) + 8 * ((packedColumn / 2) % 2);
}

__host__ __device__ constexpr int32_t columnIndex(int32_t slot, int32_t packedColumn)
{
    int32_t const block = slot / 4;
    return (block / 8) * 16 + block % 8 + (packedColumn < 4 ? 0 : 8);
}

__host__ __device__ constexpr int32_t awqUndoIndex(int32_t index)
{
    return index / 2 + 4 * (index % 2);
}

} // namespace marlin_repack
} // namespace kernel
} // namespace anet_edge_llm
