#include "modelInference.h"

#include "internvl3/internvl3VanillaInference.h"
#include "modelInferenceCatalog.h"

namespace anet_edge_llm::safety
{

SafetyStatus createModelInference(ModelInferenceDefinition const& definition, llm::ModelLocalData const& data,
    std::vector<LMStageContext> const& contexts, llm::RequestOperations& llmOperations,
    vlm::RequestOperations& visualOperations, std::unique_ptr<ModelInference>& output) noexcept
{
    switch (definition.id)
    {
    case ModelInferenceId::kInternVL3_1B_Vlm_Vanilla:
        return InternVL3VanillaInference::create(definition, data, contexts, llmOperations, visualOperations, output);
    }
    return SafetyStatus::error(SafetyStatusCode::kInvalidArgument, "Unsupported model inference recipe");
}

} // namespace anet_edge_llm::safety
