#pragma once

#include <cstdint>

namespace anet_edge_llm
{
namespace kernel
{

__device__ __forceinline__ int32_t clampSWAResidentLength(int32_t length, int32_t slidingWindowSize)
{
    if (length <= 0)
    {
        return 0;
    }
    return length < slidingWindowSize ? length : slidingWindowSize;
}

} // namespace kernel
} // namespace anet_edge_llm
