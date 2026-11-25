#pragma once

#include <cstdint>

namespace anet_edge_llm::safety::builder
{
//! Convert a fixed image-token profile to tiles without rounding; throws on invalid profiles.
int64_t getSafetyVisualTileCount(int64_t imageTokens, int64_t tokensPerTile);
} // namespace anet_edge_llm::safety::builder
