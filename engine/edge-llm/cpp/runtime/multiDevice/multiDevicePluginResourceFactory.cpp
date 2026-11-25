#include "runtime/multiDevice/multiDevicePluginResourceFactory.h"

#include "common/stringUtils.h"
#include "runtime/multiDevice/multiDevicePluginResources.h"
#include "runtime/multiDevice/tensorParallelPluginResources.h"

#include <array>
#include <stdexcept>
#include <utility>

namespace anet_edge_llm
{
namespace rt
{

namespace
{

using PluginResourceCreator
    = std::unique_ptr<MultiDevicePluginResources> (*)(MultiDevicePluginResourceConfig const& config);

std::unique_ptr<MultiDevicePluginResources> createTensorParallelPluginResources(
    MultiDevicePluginResourceConfig const& config)
{
    TensorParallelPluginResourcesConfig const resourcesConfig{
        config.groupConfig.size,
        config.localRanks,
        config.localDevices,
        config.backendHandles,
        config.ownsBackendHandles,
    };
    return std::make_unique<TensorParallelPluginResources>(resourcesConfig);
}

using PluginResourceEntry = std::pair<ParallelType, PluginResourceCreator>;

std::array<PluginResourceEntry, 1> const& pluginResourceRegistry()
{
    static std::array<PluginResourceEntry, 1> const kRegistry{
        PluginResourceEntry{ParallelType::kTensor, createTensorParallelPluginResources},
    };
    return kRegistry;
}

} // namespace

std::unique_ptr<MultiDevicePluginResources> createMultiDevicePluginResources(
    MultiDevicePluginResourceConfig const& config)
{
    for (PluginResourceEntry const& entry : pluginResourceRegistry())
    {
        if (entry.first == config.groupConfig.type)
        {
            return entry.second(config);
        }
    }
    throw std::runtime_error(format::fmtstr(
        "No plugin resource adapter is registered for '%s' parallelism.", parallelTypeName(config.groupConfig.type)));
}

} // namespace rt
} // namespace anet_edge_llm
