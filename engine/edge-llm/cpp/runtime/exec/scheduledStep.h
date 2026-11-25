#pragma once

#include <cstdint>
#include <vector>

namespace anet_edge_llm
{
namespace rt
{

using RequestId = uint64_t;
using CacheSlot = int32_t;
using StepId = uint64_t;

struct ResidentRef
{
    CacheSlot slot{-1};
    uint64_t epoch{0};
};

constexpr bool operator==(ResidentRef const& lhs, ResidentRef const& rhs) noexcept
{
    return lhs.slot == rhs.slot && lhs.epoch == rhs.epoch;
}

constexpr bool operator!=(ResidentRef const& lhs, ResidentRef const& rhs) noexcept
{
    return !(lhs == rhs);
}

enum class SequenceWork : int32_t
{
    kContext,
    kDecode,
};

struct SequenceIdentity
{
    RequestId requestId{0};
    ResidentRef resident;
};

constexpr bool operator==(SequenceIdentity const& lhs, SequenceIdentity const& rhs) noexcept
{
    return lhs.requestId == rhs.requestId && lhs.resident == rhs.resident;
}

constexpr bool operator!=(SequenceIdentity const& lhs, SequenceIdentity const& rhs) noexcept
{
    return !(lhs == rhs);
}

struct HostTokenRange
{
    int32_t const* data{nullptr};
    int32_t extent{0};
    int32_t begin{0};
    int32_t count{0};
};

struct ScheduledSequence
{
    SequenceIdentity identity;
    SequenceWork work{SequenceWork::kContext};
    int32_t queryLength{0};
    int32_t pastLength{0};
    HostTokenRange queryTokens;
    bool selectLastTokenLogits{true};
};

//! Owning, pointer-free description of one executed sequence. Suitable for scheduler ownership
//! and cross-rank consensus; queryTokens remains rank-local execution materialization.
struct ScheduledSequenceDescriptor
{
    SequenceIdentity identity;
    SequenceWork work{SequenceWork::kContext};
    int32_t queryLength{0};
    int32_t pastLength{0};
    bool selectLastTokenLogits{true};
};

constexpr bool operator==(ScheduledSequenceDescriptor const& lhs, ScheduledSequenceDescriptor const& rhs) noexcept
{
    return lhs.identity == rhs.identity && lhs.work == rhs.work && lhs.queryLength == rhs.queryLength
        && lhs.pastLength == rhs.pastLength && lhs.selectLastTokenLogits == rhs.selectLastTokenLogits;
}

struct ScheduledStep
{
    StepId id{0};
    std::vector<ScheduledSequence> sequences;
};

} // namespace rt
} // namespace anet_edge_llm
