#pragma once

#include "safety_inference/runtime/model_inference/modelInference.h"
#include "safety_inference/runtime/safetyGenerationTypes.h"
#include "safety_inference/tokenizer/tokenizerCapability.h"

namespace anet_edge_llm::safety
{

class SingleRequestTextResponse final
{
public:
    SafetyStatus formatResponse(TokenizerCapability& tokenizer, std::size_t maxResponseBytes,
        ModelInferenceResult const& result, LLMGenerationResponse& response) noexcept;

private:
    static SafetyStatus prepareText(
        std::size_t maxResponseBytes, LLMGenerationResponse& response, std::string*& text) noexcept;
    static SafetyStatus decodeText(
        TokenizerCapability& tokenizer, ModelInferenceResult const& result, std::string& text) noexcept;
};

} // namespace anet_edge_llm::safety
