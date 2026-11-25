#include "singleRequestTextResponse.h"

namespace anet_edge_llm::safety
{

SafetyStatus SingleRequestTextResponse::formatResponse(TokenizerCapability& tokenizer, std::size_t maxResponseBytes,
    ModelInferenceResult const& result, LLMGenerationResponse& response) noexcept
{
    std::string* text{nullptr};
    auto const status = prepareText(maxResponseBytes, response, text);
    if (!status.okStatus())
    {
        return status;
    }
    return decodeText(tokenizer, result, *text);
}

SafetyStatus SingleRequestTextResponse::prepareText(
    std::size_t maxResponseBytes, LLMGenerationResponse& response, std::string*& text) noexcept
{
    text = nullptr;
    if (response.outputTexts.size() != 1)
    {
        return SafetyStatus::error(SafetyStatusCode::kInvalidState, "Expected one text response");
    }
    text = &response.outputTexts.front();
    if (text->capacity() <= maxResponseBytes)
    {
        return SafetyStatus::error(SafetyStatusCode::kInvalidArgument, "Text response storage is too small");
    }
    text->resize(maxResponseBytes + 1U);
    return SafetyStatus::ok();
}

SafetyStatus SingleRequestTextResponse::decodeText(
    TokenizerCapability& tokenizer, ModelInferenceResult const& result, std::string& text) noexcept
{
    std::size_t written{0};
    auto const status = tokenizer.decodeResponse(result.generatedTokens, {text.data(), text.size()}, written);
    if (status.okStatus())
    {
        text.resize(written);
    }
    return status;
}

} // namespace anet_edge_llm::safety
