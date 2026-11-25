#pragma once

#include <cstdint>

namespace anet_edge_llm
{
namespace rt
{

//! Phase distinction for preprocessor calls — replaces the earlier `bool isPrefill` flag.
//! Extend with richer phases only when a consumer (e.g. DecodingStrategy) actually needs them.
enum class InferencePhase : uint8_t
{
    kPrefill,
    kDecode,
};

} // namespace rt
} // namespace anet_edge_llm
