#pragma once

#include "runtime/state/contextCache/blockHash.h"
#include "runtime/state/contextCache/blockIndex.h"
#include "runtime/state/contextCache/cacheRecord.h"
#include "runtime/state/contextCache/contextCacheConfig.h"
#include "runtime/state/contextCache/contextCacheTypes.h"
#include "runtime/state/contextCache/reusePlan.h"
#include "runtime/state/contextCache/specReuseContract.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace anet_edge_llm
{
namespace rt
{

//! Host-only inputs required to plan speculative context reuse.
struct SpecReusePlanInput
{
    std::vector<BlockHash> const& inputFullBlockHashes;
    int32_t inputTokenCount{};
    int32_t pageSize{};
    ContextCacheLookupPolicy lookupPolicy{ContextCacheLookupPolicy::kUseCache};
    BaseBlockIndex const& baseIndex;
    SpecStateIndex const& specIndex;
    CacheRecordStore const& records;
};

//! Speculative state carried by one active lease at publication time.
struct SpecLeaseStateView
{
    std::vector<PageId> const& pageBindings;
};

//! Host-only inputs required to describe publishable speculative state.
struct SpecPublishStateInput
{
    SpecLeaseStateView const& leaseState;
    std::vector<BlockHash> const& fullBlockHashes;
    int32_t residentStateLength{};
};

ReusePlan makeSpecReusePlan(SpecReusePlanInput const& input, SpecReuseContract const& contract);
std::optional<SpecPagedStateRecord> makeSpecPublishedState(
    SpecPublishStateInput const& input, SpecReuseContract const& contract);

} // namespace rt
} // namespace anet_edge_llm
