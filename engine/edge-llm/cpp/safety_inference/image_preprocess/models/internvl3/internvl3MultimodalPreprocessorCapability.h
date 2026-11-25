#pragma once

#include "internvlImagePlan.h"
#include "safety_inference/image_preprocess/multimodalPreprocessorCapability.h"

namespace anet_edge_llm::safety
{

class InternVL3MultimodalPreprocessorCapability final : public MultimodalPreprocessorCapability
{
public:
    SafetyStatus declareResources(
        ImageProcessingLimits const& limits, ResourceDeclaration& declaration) noexcept override;
    SafetyStatus initialize(PreparedResources const& prepared, LMStageContext const& visual) noexcept override;
    ImageProcessingPlan planImage(vlm::ImageInputView image) noexcept override;
    SafetyStatus prepareVisualInput(LMStageContext const& context, vlm::ImageInputView image) noexcept override;
    SafetyStatus deinitialize() noexcept override;

private:
    ImageProcessingLimits mLimits{};
    RuntimeMemoryView mPinnedRgb{};
    RuntimeMemoryView mDeviceRgb{};
    RuntimeMemoryView mTileScratch{};
    RuntimeTensorView const* mVisualInput{nullptr};
    cudaStream_t mStream{nullptr};
    LMStageContext const* mVisualContext{nullptr};
    InternVLTilePlan mPlan{};
    vlm::ImageInputView mPlannedImage{};
    CapabilityPreparationState mState{CapabilityPreparationState::kEMPTY};
    bool mPlanValid{false};
};

} // namespace anet_edge_llm::safety
