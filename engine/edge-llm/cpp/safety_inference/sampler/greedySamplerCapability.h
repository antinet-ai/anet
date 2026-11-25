#pragma once

#include "safety_inference/sampler/samplerCapability.h"

namespace anet_edge_llm::safety
{

class GreedySamplerCapability final : public SamplerCapability
{
public:
    SafetyStatus declareResources(int32_t vocabularySize, ResourceDeclaration& declaration) noexcept override;
    SafetyStatus initialize(PreparedResources const& prepared, llm::ModelLocalData& data, LMStageContext const& prefill,
        LMStageContext const& decode) noexcept override;
    SafetyStatus select(LMStageOutputs const& outputs, int32_t& token) noexcept override;
    SafetyStatus deinitialize() noexcept override;

private:
    RuntimeMemoryView mHostResult{};
    RuntimeMemoryView mDeviceResult{};
    RuntimeTensorView const* mPrefillLogits{nullptr};
    RuntimeTensorView const* mDecodeLogits{nullptr};
    LMStageContext const* mPrefillContext{nullptr};
    LMStageContext const* mDecodeContext{nullptr};
    cudaStream_t mStream{nullptr};
    cudaEvent_t mCompletion{nullptr};
    int32_t mVocabularySize{0};
    CapabilityPreparationState mState{CapabilityPreparationState::kEMPTY};
};

} // namespace anet_edge_llm::safety
