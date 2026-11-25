#pragma once
#include <anet_edge_llm/common/logger.h>
#include <anet_edge_llm/common/trtUtils.h>
#include <anet_edge_llm/profiling/timer.h>
#include <anet_edge_llm/runtime/llmRuntimeUtils.h>

#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string_view>

namespace anet_edge_llm
{
namespace exampleUtils
{
//! Noncryptographic FNV-1a-64 diagnostic fingerprint of the exact byte sequence.
std::string fingerprintBytes(std::string_view bytes);
//! FNV-1a-64 of token IDs encoded individually as little-endian int32, without separators.
std::string fingerprintTokenIds(std::vector<int32_t> const& tokens);
//! FNV-1a-64 of file contents, read outside measured execution.
std::string fingerprintFile(std::filesystem::path const& path);

//! Serialize actual request work and its stage/semantic-forward invocations; never records prompt text.
nlohmann::json makeBenchSample(int32_t iteration, int32_t workload, double wallTimeMs,
    rt::LLMGenerationResponse const& response, std::vector<timer::TimingSample> const& timings,
    std::vector<timer::AcceptanceSample> const& acceptance = {});
//! Request and per-invocation statistics use the shared profile formatter definitions.
nlohmann::json summarizeBenchSamples(nlohmann::json const& samples);
//! Write authoritative JSON and derived request/invocation CSV files into a new directory.
void writeBenchReport(std::filesystem::path const& directory, nlohmann::json const& report);
} // namespace exampleUtils
} // namespace anet_edge_llm
