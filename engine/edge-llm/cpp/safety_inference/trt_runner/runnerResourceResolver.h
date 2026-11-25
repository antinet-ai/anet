#pragma once

#include "../runtime/resources/runtimeResource.h"
#include "lmStageContext.h"

namespace anet_edge_llm::safety
{

//! Initialization-only conversion of a linear, non-vectorized fixed-profile binding.
SafetyStatus describeRuntimeTensor(SafetyTensorView const& tensor, int64_t profile, RuntimeTensorDesc& output) noexcept;

//! Runtime-owned object published after its factory has resolved prepared storage.
struct ModelLocalDataBinding
{
    ResourceSlotId slot{0};
    std::string name{};
    SafetyModelLocalData* object{nullptr};
};

//! Converts prepared Runner bindings into stable borrowed resource views during Initialization.
//! Runner IO/streams and the model-local registry outlive all consumers. The registry may grow while
//! factories are initialized; published objects stay at stable addresses. Destruction releases only metadata.
class RunnerResourceResolver final : public BorrowedResourceResolver
{
public:
    explicit RunnerResourceResolver(std::vector<ModelLocalDataBinding> const& modelLocalData) noexcept;
    RunnerResourceResolver(RunnerResourceResolver const&) = delete;
    RunnerResourceResolver& operator=(RunnerResourceResolver const&) = delete;

    //! Snapshot singleton-profile contexts before resolving any declarations; callable once on success.
    SafetyStatus prepare(std::vector<LMStageContext> const& contexts) noexcept;
    SafetyStatus resolve(
        RuntimeBorrowedResourceRequest const& request, RuntimeBorrowedResource& output) const noexcept override;

private:
    struct Stage
    {
        std::string id{};
        ResourceSlotId slot{0};
        cudaStream_t stream{nullptr};
        std::vector<RuntimeTensorDesc> descriptors{};
        std::vector<RuntimeTensorView> tensors{};
    };
    std::vector<ModelLocalDataBinding> const& mModelLocalData;
    std::vector<Stage> mStages{};
};

} // namespace anet_edge_llm::safety
