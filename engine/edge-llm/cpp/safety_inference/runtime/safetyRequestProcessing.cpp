#include "safetyRequestProcessing.h"

#include "model_inference/modelInferenceCatalog.h"
#include "processing/models/internvl3/internvl3RequestProcessing.h"
#include "safety_inference/embedding/models/internvl3/internvl3EmbeddingCapability.h"
#include "safety_inference/image_preprocess/models/internvl3/internvl3MultimodalPreprocessorCapability.h"
#include "safety_inference/sampler/greedySamplerCapability.h"
#include "safety_inference/tokenizer/models/internvl3/internvl3TokenizerCapability.h"

namespace anet_edge_llm::safety
{
namespace
{
std::unique_ptr<TokenizerCapability> createTokenizer(std::string_view id)
{
    return id == "internvl3_tokenizer" ? std::make_unique<InternVL3TokenizerCapability>() : nullptr;
}

std::unique_ptr<MultimodalPreprocessorCapability> createPreprocessor(std::string_view id)
{
    return id == "internvl3_multimodal_preprocessor" ? std::make_unique<InternVL3MultimodalPreprocessorCapability>()
                                                     : nullptr;
}

std::unique_ptr<EmbeddingCapability> createEmbedding(std::string_view id)
{
    return id == "fp16_vlm_embedding" ? std::make_unique<InternVL3EmbeddingCapability>() : nullptr;
}

std::unique_ptr<SamplerCapability> createSampler(std::string_view id)
{
    return id == "greedy_sampler" ? std::make_unique<GreedySamplerCapability>() : nullptr;
}
} // namespace

std::unique_ptr<SafetyRequestProcessing> createSafetyRequestProcessing(ModelInferenceDefinition const& definition)
{
    if (definition.family != SafetyModelFamily::kInternVL3_1B_Vlm)
    {
        return nullptr;
    }
    auto tokenizer = createTokenizer(definition.tokenizer);
    auto preprocessor = createPreprocessor(definition.multimodalPreprocessor);
    auto embedding = createEmbedding(definition.embedding);
    auto sampler = createSampler(definition.sampler);
    if (tokenizer == nullptr || preprocessor == nullptr || embedding == nullptr || sampler == nullptr)
    {
        return nullptr;
    }
    return std::make_unique<InternVL3RequestProcessing>(
        std::move(tokenizer), std::move(preprocessor), std::move(embedding), std::move(sampler));
}

} // namespace anet_edge_llm::safety
