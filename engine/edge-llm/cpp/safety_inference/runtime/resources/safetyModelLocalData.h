#pragma once

#include "runtimeResource.h"

namespace anet_edge_llm::safety
{

//! SafetyRuntime owns the object; payload storage is borrowed from PreparedResources.
//! Destroy the object before releasing declared resources. Destruction performs no CUDA/DLI calls.
class SafetyModelLocalData
{
public:
    virtual ~SafetyModelLocalData() = default;
};

//! Configured from immutable artifacts and stage metadata during Initialization.
class SafetyModelLocalDataFactory
{
public:
    virtual ~SafetyModelLocalDataFactory() = default;
    virtual SafetyStatus declareResources(ResourceDeclaration& output) const noexcept = 0;
    //! Construct metadata over prepared storage; transfer object ownership to SafetyRuntime.
    virtual SafetyStatus create(
        PreparedResources const& resources, std::unique_ptr<SafetyModelLocalData>& output) const noexcept = 0;
};

struct SafetyModelLocalDataPlan
{
    std::size_t resourceSlot{0};
    std::string name{};
    SafetyModelLocalDataFactory const* factory{nullptr};
};

} // namespace anet_edge_llm::safety
