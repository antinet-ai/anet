#pragma once

#include "runtime/multiDevice/multiDevicePluginResources.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace anet_edge_llm
{
namespace rt
{

//! Create and register the NCCL execution-path resources for one tensor-parallel group.
std::unique_ptr<PluginAllReducePathResources> createTensorParallelNcclResources(int32_t tpSize,
    std::vector<int32_t> localRanks, std::vector<int32_t> localDevices, std::vector<void*> ncclComms,
    bool ownsNcclComms);

} // namespace rt
} // namespace anet_edge_llm
