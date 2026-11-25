#pragma once

#include "runtime/llmRuntimeUtils.h"
#include "tokenizer/tokenEncoder.h"
#include <vector>

namespace anet_edge_llm
{
namespace rt
{
namespace action_utils
{

//! Encode past trajectory points (x,y,z) to binned trajectory token IDs for Alpamayo-style input.
std::vector<tokenizer::Rank> trajectoryToTokenIds(std::vector<PastTrajectoryPoint> const& trajectoryHistory,
    tokenizer::Rank numTrajTokens, tokenizer::Rank trajTokenStart);

} // namespace action_utils
} // namespace rt
} // namespace anet_edge_llm
