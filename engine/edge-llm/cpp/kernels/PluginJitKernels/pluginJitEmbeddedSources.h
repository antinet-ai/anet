#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace anet_edge_llm
{

enum class PluginJitProgram : uint32_t
{
    kXQA = 0,
    kNVFP4_A16_BLACKWELL_GEMV = 1,
    kQSA_INDEXER = 2,
    kNVFP4_A16_BLACKWELL_MOE = 3,
};

struct PluginJitEmbeddedSources
{
    char const* mainSourceName;
    char const* mainSource;
    std::vector<std::pair<char const*, char const*>> headers;
};

PluginJitEmbeddedSources const& getPluginJitEmbeddedSources(PluginJitProgram program);

} // namespace anet_edge_llm
