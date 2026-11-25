#pragma once

#include "common/allReducePath.h"
#include "runtime/multiDevice/parallelConfig.h"

#include <cstdint>

namespace anet_edge_llm
{
namespace rt
{

class RuntimeCollectiveResources;

//! Resource capability owned by one TensorRT plugin AllReduce execution path.
class PluginAllReducePathResources
{
public:
    virtual ~PluginAllReducePathResources() noexcept = default;

    virtual AllReducePathType type() const noexcept = 0;
    virtual bool registered() const noexcept = 0;

    //! Optional runtime-collective view supplied by communication paths such as NCCL.
    virtual RuntimeCollectiveResources* runtimeCollectives() noexcept
    {
        return nullptr;
    }
};

//! Non-owning runtime collective capability backed by communicator handles.
class RuntimeCollectiveResources
{
public:
    virtual ~RuntimeCollectiveResources() noexcept = default;

    virtual void* communicatorForRank(int32_t rank) const noexcept = 0;

    //! Abort communicators owned by this resource. Externally owned communicators are never aborted implicitly.
    //! Returns true when this resource owns the communicators and initiated (or already completed) their abort.
    virtual bool abortOwnedCommunicators() noexcept = 0;
};

//! Non-hot-path owner for plugin communication resources associated with one parallel group.
class MultiDevicePluginResources
{
public:
    virtual ~MultiDevicePluginResources() noexcept = default;

    virtual ParallelType type() const noexcept = 0;
    virtual int32_t size() const noexcept = 0;
    virtual RuntimeCollectiveResources const* runtimeCollectives() const noexcept = 0;
    virtual bool hasAllReducePath(AllReducePathType type) const noexcept = 0;
    virtual bool abortOwnedRuntimeCollectives() noexcept = 0;
};

} // namespace rt
} // namespace anet_edge_llm
