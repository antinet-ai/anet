#pragma once

#include "runtime/multiDevice/parallelConfig.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace anet_edge_llm
{
namespace rt
{

class MultiDevicePluginResources;

struct MultiDevicePluginResourceConfig
{
    ParallelGroupConfig groupConfig{};
    std::vector<int32_t> localRanks{};
    std::vector<int32_t> localDevices{};
    std::vector<void*> backendHandles{};
    bool ownsBackendHandles{true}; //!< Transfer ownership of non-empty externally supplied backend handles.
};

//! Create plugin communication resources for one registered parallel group type.
std::unique_ptr<MultiDevicePluginResources> createMultiDevicePluginResources(
    MultiDevicePluginResourceConfig const& config);

} // namespace rt
} // namespace anet_edge_llm
