#pragma once

#include "safety_inference/runtime/processing/singleRequestTextResponse.h"
#include "safety_inference/runtime/safetyRequestProcessing.h"

#include <memory>

namespace anet_edge_llm::safety
{

class InternVL3RequestProcessing final : public SafetyRequestProcessing
{
public:
    InternVL3RequestProcessing(std::unique_ptr<TokenizerCapability> tokenizer,
        std::unique_ptr<MultimodalPreprocessorCapability> preprocessor, std::unique_ptr<EmbeddingCapability> embedding,
        std::unique_ptr<SamplerCapability> sampler) noexcept;
    SafetyStatus configure(SafetyRuntimeArtifactBundle const& artifacts, nlohmann::json const& llmConfig,
        nlohmann::json const& visualConfig) noexcept override;
    ProcessingConfiguration const& configuration() const noexcept override;
    ProcessingCapabilitySet capabilities() noexcept override;
    SafetyStatus prepareRequest(LLMGenerationRequest const& request, ProcessingRequest& prepared) noexcept override;
    SafetyStatus validateResponse(
        LLMGenerationRequest const& request, LLMGenerationResponse const& response) const noexcept override;
    SafetyStatus formatResponse(ModelInferenceResult const& result, LLMGenerationResponse& response) noexcept override;

private:
    SafetyStatus validateRequest(LLMGenerationRequest const& request) const noexcept;
    SafetyStatus extractImage(LLMGenerationRequest::Request const& input, vlm::ImageInputView& image) const noexcept;
    SafetyStatus expandPrompt(LLMGenerationRequest::Request const& input, std::size_t imageTokenCount,
        ExpandedTokenResult& expanded) noexcept;
    SafetyStatus buildRequest(LLMGenerationRequest::Request const& input, vlm::ImageInputView image,
        int64_t maxGeneratedTokens, ProcessingRequest& output) noexcept;

    std::unique_ptr<TokenizerCapability> mTokenizer;
    std::unique_ptr<MultimodalPreprocessorCapability> mPreprocessor;
    std::unique_ptr<EmbeddingCapability> mEmbedding;
    std::unique_ptr<SamplerCapability> mSampler;
    ProcessingConfiguration mConfiguration{};
    CapabilityPreparationState mState{CapabilityPreparationState::kEMPTY};
    SingleRequestTextResponse mTextResponse{};
};

} // namespace anet_edge_llm::safety
