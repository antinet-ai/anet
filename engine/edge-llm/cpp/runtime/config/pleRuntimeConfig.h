#pragma once

#include <cstdint>
#include <string>

namespace anet_edge_llm
{
namespace rt
{
enum class PleResidency
{
    kRESIDENT,
    kCACHED
};

//! Runtime storage choice; both policies consume the same pool/map engine.
struct PleRuntimeConfig
{
    PleResidency residency{PleResidency::kRESIDENT};
    int32_t cacheSlots{0};  //!< Includes the zero slot; required for cached residency.
    std::string filePath{}; //!< Explicit PLE data file; empty selects the checkpoint source.
};
} // namespace rt
} // namespace anet_edge_llm
