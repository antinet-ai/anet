#pragma once

#include "modelInferenceTypes.h"

#include <memory>
#include <vector>

namespace anet_edge_llm::safety
{

struct ModelInferenceDefinition;
struct ProcessingRequest;

namespace llm
{
struct ModelLocalData;
class RequestOperations;
} // namespace llm

namespace vlm
{
class RequestOperations;
} // namespace vlm

struct ModelInferenceResult
{
    TokenIdView generatedTokens{};
    FinishReason finishReason{FinishReason::kNotFinished};
    int32_t contextLength{0};
};

//! Model inference uses this narrow Runner interface to select and execute configured stages.
class ModelInferenceRunner
{
public:
    virtual ~ModelInferenceRunner() = default;
    virtual SafetyStatus runLMStage(LMStageId stage, std::size_t slot, LMStageOutputs& outputs,
        LMStagePrepareCallback prepare, void* userData) noexcept = 0;
};

//! Recipe-selected request orchestration owned by SafetyRuntime.
class ModelInference
{
public:
    virtual ~ModelInference() = default;
    virtual SafetyStatus run(ModelInferenceRunner& runner, ProcessingRequest const& request, TokenIdBuffer output,
        ModelInferenceResult& result) const noexcept = 0;
};

//! Construct request orchestration for one admitted model recipe.
SafetyStatus createModelInference(ModelInferenceDefinition const& definition, llm::ModelLocalData const& data,
    std::vector<LMStageContext> const& contexts, llm::RequestOperations& llmOperations,
    vlm::RequestOperations& visualOperations, std::unique_ptr<ModelInference>& output) noexcept;

} // namespace anet_edge_llm::safety
