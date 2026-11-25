#pragma once

#include "common/cudaMacros.h"

#include <cstdint>

namespace anet_edge_llm
{

//! Resolve the effective NVFP4 MoE PDL mode without referencing CUDA launch
//! attributes. The generated CuTe DSL wrapper consumes the result as a runtime
//! Int32 launch argument, so one AOT artifact supports both the PDL and legacy
//! launch paths.
constexpr bool useNvfp4MoePdl(
    bool requested, int32_t smVersion, bool toolchainSupportsPdl = SUPPORTS_PROGRAMMATIC_DEPENDENT_LAUNCH != 0) noexcept
{
    return requested && toolchainSupportsPdl && smVersion >= 90;
}

} // namespace anet_edge_llm
