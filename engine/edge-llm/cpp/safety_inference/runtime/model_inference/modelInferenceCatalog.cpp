#include "modelInferenceCatalog.h"

namespace anet_edge_llm::safety
{
namespace
{
constexpr std::string_view kLLM_PLUGINS[]{"Attention"};
constexpr ExecutorDefinition kEXECUTORS[]{
    {"internvl3_visual_executor", EngineRole::kVisual, nullptr, 0},
    {"llm_executor", EngineRole::kLlm, kLLM_PLUGINS, 1},
};
constexpr LMStageDefinition kSTAGES[]{
    {"visual_encode", LMStageKind::kVisualEncoder, 0, 0, 0, 0},
    {"prefill", LMStageKind::kLlmPrefill, 1, 0, 0, 0},
    {"decode", LMStageKind::kLlmDecode, 1, 1, 0, 0},
};
constexpr ModelInferenceDefinition kINTERNVL3_VANILLA{ModelInferenceId::kInternVL3_1B_Vlm_Vanilla,
    SafetyModelFamily::kInternVL3_1B_Vlm, SafetyDecodingStrategyKind::kVanillaAutoregressive, "internvl3_tokenizer",
    "internvl3_multimodal_preprocessor", "fp16_vlm_embedding", "greedy_sampler", kEXECUTORS, 2, kSTAGES, 3, 1, 1};
} // namespace

LMStageDefinition const* ModelInferenceDefinition::findStage(LMStageKind kind) const noexcept
{
    LMStageDefinition const* result = nullptr;
    for (std::size_t i = 0; i < stageCount; ++i)
    {
        if (stages[i].kind == kind)
        {
            result = &stages[i];
            break;
        }
    }
    return result;
}

ModelInferenceDefinition const* findModelInferenceDefinition(ModelInferenceId id) noexcept
{
    return id == ModelInferenceId::kInternVL3_1B_Vlm_Vanilla ? &kINTERNVL3_VANILLA : nullptr;
}

} // namespace anet_edge_llm::safety
