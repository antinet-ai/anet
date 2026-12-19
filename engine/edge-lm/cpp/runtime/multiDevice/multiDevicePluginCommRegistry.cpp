#include "runtime/multiDevice/multiDevicePluginCommRegistry.h"

#include "common/logger.h"
#include "common/trtUtils.h"
#include "runtime/multiDevice/ncclCollectiveBackend.h"

namespace anet_edge_lm
{
namespace rt
{

namespace
{

constexpr char const* kRegisterNcclPluginSymbol = "anetEdgeLmRegisterNcclCommForAllReducePlugin";
constexpr char const* kUnregisterNcclPluginSymbol = "anetEdgeLmUnregisterNcclCommForAllReducePlugin";
using RegisterNcclPluginFn = bool (*)(int, void*, void*);
using UnregisterNcclPluginFn = bool (*)(int, void*);

} // namespace

bool registerNcclCommForAllReducePlugin(int32_t deviceId, void* ncclComm) noexcept
{
    auto registerNccl = reinterpret_cast<RegisterNcclPluginFn>(getLoadedAnetEdgeLmPluginSymbol(kRegisterNcclPluginSymbol));
    if (registerNccl == nullptr)
    {
        LOG_WARNING("%s not found in plugin - skipping NCCL plugin registration.", kRegisterNcclPluginSymbol);
        return false;
    }

    void* allReduceFn = NcclCollectiveBackend::allReduceFunction();
    if (allReduceFn == nullptr)
    {
        LOG_WARNING("NCCL allReduce function is unavailable - skipping NCCL plugin registration.");
        return false;
    }

    if (!registerNccl(deviceId, ncclComm, allReduceFn))
    {
        LOG_WARNING("%s rejected the NCCL plugin registration for device %d.", kRegisterNcclPluginSymbol, deviceId);
        return false;
    }
    return true;
}

bool unregisterNcclCommForAllReducePlugin(int32_t deviceId, void* ncclComm) noexcept
{
    auto unregisterNccl
        = reinterpret_cast<UnregisterNcclPluginFn>(getLoadedAnetEdgeLmPluginSymbol(kUnregisterNcclPluginSymbol));
    if (unregisterNccl == nullptr)
    {
        LOG_WARNING(
            "%s not found in plugin - unable to unregister NCCL plugin resources.", kUnregisterNcclPluginSymbol);
        return false;
    }

    if (!unregisterNccl(deviceId, ncclComm))
    {
        LOG_WARNING(
            "%s did not find a matching NCCL registration for device %d.", kUnregisterNcclPluginSymbol, deviceId);
        return false;
    }
    return true;
}

} // namespace rt
} // namespace anet_edge_lm
