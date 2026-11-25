#pragma once

#include <array>
#include <nlohmann/json.hpp>

namespace anet_edge_llm
{

//! Return whether an engine config carries any legacy speculative-decoding marker.
inline bool configRevealsSpecDecode(nlohmann::json const& config)
{
    constexpr std::array<char const*, 16> kTOP_LEVEL_FLAGS{"eagle_base", "is_eagle3_draft", "mtp_base", "is_mtp_draft",
        "mtp_tree_base", "dflash_base", "dflash_tree_base", "is_dflash_draft", "jetspec_base", "jetspec_tree_base",
        "is_jetspec_draft", "dspark_base", "is_dspark_draft", "gemma4_mtp_base", "gemma4_mtp_draft",
        "shares_target_kv"};
    for (char const* flag : kTOP_LEVEL_FLAGS)
    {
        if (config.value(flag, false))
        {
            return true;
        }
    }

    auto const builderConfig = config.find("builder_config");
    return builderConfig != config.end() && builderConfig->is_object()
        && (builderConfig->value("spec_base", false) || builderConfig->value("spec_draft", false));
}

} // namespace anet_edge_llm
