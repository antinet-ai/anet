#pragma once

#include "runtime/config/deploymentConfig.h"
#include "runtime/config/pleRuntimeConfig.h"
#include "runtime/config/runtimeBenchmarkOptions.h"
#include "runtime/multiDevice/parallelConfig.h"
#include "runtime/state/contextCache/contextCacheConfig.h"

#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>

namespace anet_edge_llm
{
namespace rt
{

//! Caller-selected deployment policies and artifact locations, separate from resolved engine metadata.
struct DeploymentOptions
{
    std::string engineDir{};
    std::string multimodalEngineDir{};
    std::unordered_map<std::string, std::string> loraWeightsMap{};
    std::optional<SpecDecodeDraftingConfig> draftingConfig{};
    ContextCacheConfig contextCacheConfig{};
    PleRuntimeConfig pleConfig{};
    std::string checkpointDir{};
    std::string draftCheckpointDir{};
    ParallelConfig parallelConfig{};
    std::optional<std::filesystem::path> runtimeCachePath{}; //!< TRT-RTX runtime cache file path.
    RuntimeBenchmarkOptions benchmark{};
    bool offloadEmbedding{false}; //!< Keep embedding storage in CUDA-pinned host memory, using the same GPU lookup.
};

} // namespace rt
} // namespace anet_edge_llm
