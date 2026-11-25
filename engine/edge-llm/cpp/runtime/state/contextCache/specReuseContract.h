#pragma once

#include "runtime/config/deploymentConfig.h"
#include "runtime/state/contextCache/contextCacheTypes.h"

#include <cstdint>
#include <optional>

namespace anet_edge_llm::rt
{

//! Resolve the deployment's speculative context-reuse contract. NONE returns nullopt; unsupported modes throw.
std::optional<SpecReuseContract> resolveSpecReuseContract(DeploymentConfig const& deployment);

int32_t replayPages(SpecReuseContract const& contract, int32_t pageSize);

} // namespace anet_edge_llm::rt
