#pragma once

#include "safety_inference/runtime/model_inference/llm/llmRequestContext.h"
#include "safety_inference/runtime/model_inference/modelInferenceCatalog.h"
#include "safety_inference/runtime/model_inference/multimodal/vlmRequestContext.h"

namespace anet_edge_lm::safety
{

//! Composes shared request operations; all referenced runtime data remains externally owned.
class InternVL3RequestContext
{
public:
    InternVL3RequestContext(llm::RequestContext& llm, vlm::RequestContext& visual) noexcept
        : mLLM(llm)
        , mVisual(visual)
    {
    }

    SafetyStatus prepareLMStageInputs(LMStageDefinition const& stage, LMStageContext const& context) noexcept
    {
        SafetyStatus status = SafetyStatus::ok();
        if (stage.kind == LMStageKind::kVisualEncoder)
        {
            status = mVisual.prepareVisualStageInputs(context);
        }
        else
        {
            status = mLLM.prepareLMStageInputs(stage.id, context);
            if (status.okStatus() && stage.kind == LMStageKind::kLlmPrefill)
            {
                status = mVisual.prepareLanguageModelPrefillInputs(context);
            }
        }
        return status;
    }

private:
    llm::RequestContext& mLLM;
    vlm::RequestContext& mVisual;
};

} // namespace anet_edge_lm::safety
