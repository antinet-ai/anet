#pragma once

#include "common/tensor.h"
#include <array>
#include <functional>

namespace anet_edge_llm::rt
{
//! Gather two FP16 shards already encoded at their final offsets in the output allocation.
using VisionGatherFn = std::function<bool(void*, int32_t, int32_t, cudaStream_t)>;

//! Validate and gather one rank-local visual output, then expose its full token-major shape.
bool gatherVisionTensor(Tensor& local, std::array<int64_t, 2> const& tokenCounts, int32_t rank,
    VisionGatherFn const& gather, cudaStream_t stream);

//! Callbacks enqueue FP16 collectives on stream; each rank's shard is already at its final offset.
//! Callback arguments are (send, receive, count, stream) and (buffer, count, root, stream).
template <typename AllGather, typename Broadcast>
bool gatherVisionShards(void* buffer, int32_t rank0Count, int32_t rank1Count, int32_t rank, AllGather const& allGather,
    Broadcast const& broadcast, cudaStream_t stream)
{
    auto* rank1Buffer = static_cast<uint16_t*>(buffer) + rank0Count;
    if (rank0Count == rank1Count)
    {
        void const* sendBuffer = rank == 0 ? buffer : rank1Buffer;
        return allGather(sendBuffer, buffer, rank0Count, stream);
    }
    return broadcast(buffer, rank0Count, 0, stream) && broadcast(rank1Buffer, rank1Count, 1, stream);
}
} // namespace anet_edge_llm::rt
