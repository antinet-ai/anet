#pragma once

#include "runtime/multiDevice/parallelConfig.h"

#include <cstdint>
#include <cuda_runtime_api.h>
#include <unordered_map>
#include <vector>

namespace anet_edge_llm
{
namespace rt
{

//! Rank placement and execution handles supplied to the coordinator. Empty streams are created by the runtime.
struct RuntimeResources
{
    std::vector<int32_t> localRanks{};
    std::unordered_map<int32_t, int32_t> localRankDevices{};
    std::vector<cudaStream_t> localStreams{};
    bool ownsLocalStreams{true};
    std::vector<ParallelBackendHandles> backendHandles{};
};

} // namespace rt
} // namespace anet_edge_llm
