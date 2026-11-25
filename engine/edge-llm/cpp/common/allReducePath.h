#pragma once

namespace anet_edge_llm
{

//! Communication implementations available to an AllReduce execution path.
enum class AllReducePathType
{
    kNccl,
};

//! Result of attempting one AllReduce execution path.
enum class AllReduceExecutionStatus
{
    kUnavailable,
    kSuccess,
    kFailure,
};

} // namespace anet_edge_llm
