#pragma once

#include "../runtime/model_inference/modelInferenceTypes.h"
#include "safetyTensorView.h"

#include <cuda_runtime_api.h>

#include <string>
#include <vector>

namespace anet_edge_llm
{
namespace safety
{

struct SafetyProfileMetadata;
struct SafetyProfileResources;

using ResourceSlotId = size_t;

//! A model-local buffer supplied by the declared-resource owner during Initialization.
struct SafetyModelLocalResourceView
{
    std::string name;
    void* data{nullptr};
    size_t sizeInBytes{0};
};

struct SafetyModelLocalResourceRequirement
{
    std::string name;
    size_t minimumBytes{0};
};

//! Logical assignment only; no resource ownership or device handles.
struct LMStagePlan
{
    std::string id;
    ResourceSlotId slot{0};
    size_t executorIndex{0};
    std::vector<int64_t> profiles;
    std::vector<SafetyModelLocalResourceRequirement> modelLocalResources;
};

struct LMStageProfileView
{
    SafetyProfileMetadata const* metadata{nullptr};
    SafetyProfileResources const* resources{nullptr};
    std::vector<SafetyTensorView> tensors{};
};

//! Immutable after readiness. Stage/slot pairs sharing an executor also share its fixed IO storage.
//! Model-local buffers, executor metadata, IO buffers, and streams are non-owning views.
struct LMStageContext
{
    LMStagePlan plan;
    cudaStream_t mainStream{nullptr};
    std::vector<LMStageProfileView> profiles;
    std::vector<SafetyModelLocalResourceView> modelLocalResources;
    bool complete{false};

    //! Pure cached lookup; returned metadata borrows the context's fixed IO storage.
    SafetyStatus getTensorView(int64_t profile, std::string_view name, SafetyTensorView const*& output) const noexcept;

    //! Name-only lookup requires a singleton profile; it never chooses among multiple admitted profiles.
    SafetyStatus getTensorView(std::string_view name, SafetyTensorView const*& output) const noexcept;
};

namespace detail
{
//! Initialization-only SDK adapter; cached lookups do not allocate or inspect SDK state.
SafetyStatus initializeTensorViews(LMStageProfileView& profile) noexcept;
} // namespace detail

} // namespace safety
} // namespace anet_edge_llm
