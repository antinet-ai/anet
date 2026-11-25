#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>

namespace anet_edge_llm::safety::builder
{
//! Derive projected InternVL tokens per tile; throws on missing or invalid model metadata.
int64_t getInternVLTokensPerBlock(nlohmann::json const& modelConfig);
} // namespace anet_edge_llm::safety::builder
