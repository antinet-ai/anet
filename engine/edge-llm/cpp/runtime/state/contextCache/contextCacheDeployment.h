#pragma once

#include "runtime/config/deploymentConfig.h"
#include "runtime/state/contextCache/specReuseContract.h"
#include "runtime/state/swaKVCacheState.h"

#include <cstdint>
#include <optional>

namespace anet_edge_llm::rt
{

//! Base-model state topology for a cache-enabled deployment.
enum class ContextCacheModelStateKind : uint8_t
{
    kAttentionOnly,
    kPureRecurrent,
    kHybrid,
};

//! Orthogonal deployment profile consumed by the context-cache coordinator.
struct ContextCacheDeploymentProfile
{
    ContextCacheModelStateKind baseStateKind{};
    std::optional<SpecReuseContract> specReuseContract;
    std::optional<SwaCacheConfig> swaConfig;

    bool hasAttention() const noexcept
    {
        return baseStateKind != ContextCacheModelStateKind::kPureRecurrent;
    }

    bool isHybrid() const noexcept
    {
        return baseStateKind == ContextCacheModelStateKind::kHybrid;
    }

    bool isPureRecurrent() const noexcept
    {
        return baseStateKind == ContextCacheModelStateKind::kPureRecurrent;
    }

    bool usesCheckpointReuse() const noexcept
    {
        return isHybrid() || isPureRecurrent();
    }

    bool isSpeculative() const noexcept
    {
        return specReuseContract.has_value();
    }

    bool ownsPagedSpecState() const noexcept
    {
        return isSpeculative() && specReuseContract->ownsPagedSpecState;
    }

    bool usesBoundedSwa() const noexcept
    {
        return swaConfig.has_value();
    }
};

//! Validate the logical deployment contract and return its context-cache profile.
//!
//! This is an early configuration gate. Request-level policy such as greedy-only EAGLE, media bypass, and
//! full-hidden-output bypass is selected before admission by the runtime. Physical binding compatibility is validated
//! separately after the engines are loaded.
//! @throws std::runtime_error when a requested cache-enabled deployment is outside the supported matrix; callers must
//! fail initialization rather than silently changing the configured execution mode
ContextCacheDeploymentProfile validateContextCacheDeployment(DeploymentConfig const& deployment);

} // namespace anet_edge_llm::rt
