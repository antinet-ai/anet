#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <vector>

namespace anet_edge_llm
{
namespace rt
{

enum class CollectiveDataType;

//! NCCL unique ID storage without exposing NCCL headers to runtime consumers.
struct NcclUniqueId
{
    char internal[128];
};

//! Dynamically loaded NCCL collective backend shared by parallel collectives and plugin resource registration.
namespace NcclCollectiveBackend
{
inline constexpr int32_t kSuccess = 0;
inline constexpr int32_t kUnavailable = -1;

//! Load NCCL and all required symbols, or throw on failure.
void load();

//! Return true if NCCL has already been loaded successfully.
bool isLoaded() noexcept;

//! Create one NCCL unique ID.
void getUniqueId(NcclUniqueId& uniqueId);

//! Initialize one rank's communicator from an exchanged NCCL unique ID.
void initRank(void** comm, int32_t size, NcclUniqueId const& uniqueId, int32_t rank);

//! Initialize all ranks in one process using ncclCommInitAll.
std::vector<void*> initAll(std::vector<int32_t> const& devices);

//! Destroy one communicator handle.
void destroyComm(void* comm) noexcept;

//! Abort one communicator handle to release peers blocked in a collective.
void abortComm(void* comm) noexcept;

//! Abort a group of communicator handles.
void abortComms(std::vector<void*> const& comms) noexcept;

//! Destroy a group of communicator handles.
void destroyComms(std::vector<void*> const& comms) noexcept;

void allReduce(void const* sendBuffer, void* recvBuffer, size_t count, CollectiveDataType dataType, void* comm,
    cudaStream_t stream);
void allGather(void const* sendBuffer, void* recvBuffer, size_t sendCount, CollectiveDataType dataType, void* comm,
    cudaStream_t stream);
void broadcast(void const* sendBuffer, void* recvBuffer, size_t count, CollectiveDataType dataType, int32_t rootRank,
    void* comm, cudaStream_t stream);

//! Raw noexcept NCCL calls for callers that need to convert failures into status returns.
int32_t allReduceRaw(void const* sendBuffer, void* recvBuffer, size_t count, CollectiveDataType dataType, void* comm,
    cudaStream_t stream) noexcept;
int32_t allGatherRaw(void const* sendBuffer, void* recvBuffer, size_t sendCount, CollectiveDataType dataType,
    void* comm, cudaStream_t stream) noexcept;
int32_t broadcastRaw(void const* sendBuffer, void* recvBuffer, size_t count, CollectiveDataType dataType,
    int32_t rootRank, void* comm, cudaStream_t stream) noexcept;

//! Function pointer used by TensorRT plugins that call ncclAllReduce directly.
void* allReduceFunction() noexcept;

} // namespace NcclCollectiveBackend

} // namespace rt
} // namespace anet_edge_llm
