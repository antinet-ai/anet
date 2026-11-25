#pragma once

#include "runtime/state/contextCache/blockHash.h"
#include "runtime/state/contextCache/contextCacheTypes.h"
#include "runtime/state/swaKVCacheState.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <optional>
#include <unordered_map>
#include <vector>

namespace anet_edge_llm
{
namespace rt
{

//! Exact lookup identity for one published sequence-state checkpoint.
//!
//! The terminal chained hash plus full-block count identifies one logical endpoint in this runtime-local cache.
struct CacheRecordKey
{
    BlockHash terminalHash{};
    int32_t fullBlockCount{};
};

inline bool operator==(CacheRecordKey const& lhs, CacheRecordKey const& rhs) noexcept
{
    return lhs.terminalHash == rhs.terminalHash && lhs.fullBlockCount == rhs.fullBlockCount;
}

//! Exact identity of an atomic recurrent checkpoint.
struct HybridCheckpointKey
{
    BlockHash exactPrefixDigest{};
    int32_t exactLength{};
};

inline bool operator==(HybridCheckpointKey const& lhs, HybridCheckpointKey const& rhs) noexcept
{
    return lhs.exactPrefixDigest == rhs.exactPrefixDigest && lhs.exactLength == rhs.exactLength;
}

//! Full-page speculative state retained by one published record.
struct SpecPagedStateRecord
{
    std::vector<PageId> pagePath;
};

inline bool operator==(SpecPagedStateRecord const& lhs, SpecPagedStateRecord const& rhs) noexcept
{
    return lhs.pagePath == rhs.pagePath;
}

} // namespace rt
} // namespace anet_edge_llm

namespace std
{

template <>
struct hash<anet_edge_llm::rt::CacheRecordKey>
{
    size_t operator()(anet_edge_llm::rt::CacheRecordKey const& key) const noexcept
    {
        constexpr size_t kHASH_COMBINE_CONSTANT = static_cast<size_t>(0x9E3779B97F4A7C15ULL);
        size_t combined = hash<anet_edge_llm::rt::Hash128>{}(key.terminalHash);
        size_t const fullBlockCountHash = hash<int32_t>{}(key.fullBlockCount);
        combined ^= fullBlockCountHash + kHASH_COMBINE_CONSTANT + (combined << 6U) + (combined >> 2U);
        return combined;
    }
};

template <>
struct hash<anet_edge_llm::rt::HybridCheckpointKey>
{
    size_t operator()(anet_edge_llm::rt::HybridCheckpointKey const& key) const noexcept
    {
        constexpr size_t kHASH_COMBINE_CONSTANT = static_cast<size_t>(0x9E3779B97F4A7C15ULL);
        size_t combined = hash<anet_edge_llm::rt::Hash128>{}(key.exactPrefixDigest);
        auto combine
            = [&](size_t value) { combined ^= value + kHASH_COMBINE_CONSTANT + (combined << 6U) + (combined >> 2U); };
        combine(hash<int32_t>{}(key.exactLength));
        return combined;
    }
};

} // namespace std

namespace anet_edge_llm
{
namespace rt
{

//! Complete reusable state retained at one publication endpoint.
//!
//! A record stores a full base path, optional method-specific speculative state, an optional bounded-SWA endpoint, and
//! any recurrent or partial-page snapshots. ContextCacheManager gives each listed resource one cache reference, so
//! evicting a branch releases only that record's ownership while shared ancestors remain resident through other
//! records.
struct CacheRecord
{
    RecordId id{};
    CacheRecordKey key{};
    std::vector<BlockHash> logicalBlockHashes;
    std::vector<PageId> basePagePath;
    std::optional<SpecPagedStateRecord> specState;
    std::optional<int32_t> recurrentSnapshotSlot;
    std::optional<int32_t> partialKvSnapshotSlot;
    std::optional<int32_t> exactCheckpointLength;
    std::optional<SwaWindowState> swaWindowState;

    std::vector<ResourceId> resources() const;
    std::optional<HybridCheckpointKey> hybridKey() const;
};

struct RecordInsertResult
{
    RecordId id{};
    bool inserted{};
};

//! Owns complete cache records and their exact-key and record-level LRU indexes.
//!
//! The store owns host metadata but does not modify ResourcePools references or base/draft lookup indices; those
//! cross-component updates belong to ContextCacheManager. Insertion updates the record map, exact-key index, and LRU
//! as one transaction. An exact duplicate reuses the existing record and promotes it to MRU.
class CacheRecordStore
{
public:
    explicit CacheRecordStore(int32_t maxRecords);
    CacheRecordStore(CacheRecordStore const&) = delete;
    CacheRecordStore& operator=(CacheRecordStore const&) = delete;
    CacheRecordStore(CacheRecordStore&&) = delete;
    CacheRecordStore& operator=(CacheRecordStore&&) = delete;

    //! Insert with the strong exception guarantee. An exact duplicate is touched, not replaced.
    //! This store does not enforce maxRecords; the manager may hold one transient extra during atomic publication.
    RecordInsertResult insert(CacheRecord record);
    std::optional<RecordId> find(CacheRecordKey const& key) const;
    std::optional<RecordId> findHybrid(HybridCheckpointKey const& key) const;
    //! Ready checkpoint lengths in descending order, excluding exact-input and longer endpoints.
    std::vector<int32_t> hybridCandidateLengths(int32_t inputTokenCount) const;
    CacheRecord const& get(RecordId id) const;
    bool contains(RecordId id) const noexcept;
    //! Attach coherent speculative state to a base-only record without changing base identity or record ownership.
    void setSpecState(RecordId id, SpecPagedStateRecord state);
    void touch(RecordId id);
    CacheRecord erase(RecordId id);
    std::vector<RecordId> lruToMru() const;
    size_t size() const noexcept;
    int32_t maxRecords() const noexcept;

private:
    struct Entry
    {
        CacheRecord record;
        std::list<RecordId>::iterator lruPosition;
    };

    RecordId mNextId{1};
    int32_t mMaxRecords{};
    std::list<RecordId> mLru;
    std::unordered_map<RecordId, Entry> mRecords;
    std::unordered_map<CacheRecordKey, RecordId> mExactIndex;
    std::unordered_map<HybridCheckpointKey, RecordId> mHybridIndex;
};

} // namespace rt
} // namespace anet_edge_llm
