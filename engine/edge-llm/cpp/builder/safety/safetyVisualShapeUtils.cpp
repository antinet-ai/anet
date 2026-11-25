#include "builder/safety/safetyVisualShapeUtils.h"

#include <stdexcept>

namespace anet_edge_llm::safety::builder
{
int64_t getSafetyVisualTileCount(int64_t imageTokens, int64_t tokensPerTile)
{
    if (imageTokens <= 0 || tokensPerTile <= 0 || imageTokens % tokensPerTile != 0)
    {
        throw std::invalid_argument("Safety visual MSS imageTokens must be a positive multiple of tokens per tile.");
    }
    return imageTokens / tokensPerTile;
}
} // namespace anet_edge_llm::safety::builder
