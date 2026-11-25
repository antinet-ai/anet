#pragma once

#include "safety_inference/embedding/embeddingCapability.h"
#include "safety_inference/runtime/model_inference/llm/llmModelLocalData.h"

#include <cuda_fp16.h>

namespace anet_edge_llm::safety
{

class InternVL3EmbeddingCapability final : public EmbeddingCapability
{
public:
    SafetyStatus declareResources(EmbeddingArtifactSpec const& artifact, ProcessingLimits const& limits,
        ResourceDeclaration& declaration) noexcept override;
    SafetyStatus initialize(EmbeddingArtifactSpec const& artifact, PreparedResources const& prepared,
        LMStageContext const& visual, LMStageContext const& prefill, LMStageContext const& decode) noexcept override;
    SafetyStatus embedPrompt(LMStageContext const& context, TokenIdView prompt) noexcept override;
    SafetyStatus embedDecodeToken(LMStageContext const& context, int32_t token, int32_t kvLength) noexcept override;
    SafetyStatus overlayVisualEmbeddings(LMStageContext const& context, LMStageOutputs const& outputs,
        std::size_t imageOffset, std::size_t imageTokenCount) noexcept override;
    SafetyStatus initializeModelData(llm::ModelLocalData& data) noexcept override;
    SafetyStatus prepareWarmup(LMStageContext const& context, int64_t profile) noexcept override;
    SafetyStatus deinitialize() noexcept override;

private:
    SafetyStatus embed(LMStageContext const& context, TokenIdView tokens, int32_t kvLength) noexcept;
    SafetyStatus writeControls(llm::StageResources const& stage, std::size_t tokenCount, int32_t kvLength) noexcept;
    EmbeddingArtifactSpec mArtifact{};
    ProcessingLimits mLimits{};
    RuntimeMemoryView mUpload{};
    RuntimeTensorView const* mVisualOutput{nullptr};
    llm::ModelLocalData* mData{nullptr};
    LMStageContext const* mVisualContext{nullptr};
    LMStageContext const* mPrefillContext{nullptr};
    LMStageContext const* mDecodeContext{nullptr};
    cudaStream_t mStream{nullptr};
    cudaEvent_t mInitializationCompletion{nullptr};
    CapabilityPreparationState mState{CapabilityPreparationState::kEMPTY};
};

} // namespace anet_edge_llm::safety
