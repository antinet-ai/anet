#pragma once

#include "../llm/llmModelLocalData.h"
#include "../llm/llmRequestContext.h"
#include "../modelInference.h"

namespace anet_edge_llm::safety
{

//! Request orchestration using Runner-selected contexts and its synchronous preparation callback.
//! SafetyRuntime checks its fatal admission gate before entry and reports any returned failure.
class InternVL3VanillaInference final : public ModelInference
{
public:
    //! Initialization-only binding to validated Runner contexts and model-local storage.
    //! Contexts and operations outlive this object; processing setup and warmup precede request admission.
    static SafetyStatus create(ModelInferenceDefinition const& definition, llm::ModelLocalData const& data,
        std::vector<LMStageContext> const& contexts, llm::RequestOperations& llmOperations,
        vlm::RequestOperations& visualOperations, std::unique_ptr<ModelInference>& output) noexcept;

    InternVL3VanillaInference(ModelInferenceDefinition const& definition, llm::RuntimeData const& llmData,
        vlm::RequestOperations& visualOperations, LMStageContext const& visualContext) noexcept
        : mDefinition(definition)
        , mLLMData(llmData)
        , mVisualOperations(visualOperations)
        , mVisualContext(visualContext)
    {
    }

    SafetyStatus run(ModelInferenceRunner& runner, ProcessingRequest const& request, TokenIdBuffer output,
        ModelInferenceResult& result) const noexcept override;

private:
    ModelInferenceDefinition const& mDefinition;
    llm::RuntimeData const mLLMData;
    vlm::RequestOperations& mVisualOperations;
    LMStageContext const& mVisualContext;
};

} // namespace anet_edge_llm::safety
