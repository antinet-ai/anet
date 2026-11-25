#pragma once

#include "common/cudaMacros.h"

#include <cstdint>

namespace anet_edge_llm
{

//! Resolve the effective SM12x GDN PDL mode. The same value selects the dual-role
//! fused Q/K normalization and fused GDN prefill launch modes.
constexpr bool useGdnPdl(bool requested, int32_t seqLen, int32_t smVersion,
    bool toolchainSupportsPdl = SUPPORTS_PROGRAMMATIC_DEPENDENT_LAUNCH != 0) noexcept
{
    return requested && toolchainSupportsPdl && seqLen > 1 && (smVersion == 120 || smVersion == 121);
}

} // namespace anet_edge_llm
