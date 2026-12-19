#include "runtime/state/contextCache/contextCacheDeployment.h"

#include "common/checkMacros.h"
#include "common/pagedKvTypes.h"

#include <algorithm>
#include <string>
#include <vector>

namespace anet_edge_lm::rt
{
namespace
{

void validateStateContract(LLMEngineConfig const& config, char const* label)
{
    int32_t const attentionCount = static_cast<int32_t>(
        std::count(config.layerTypes.begin(), config.layerTypes.end(), HybridCacheManager::LayerType::kAttention));
    int32_t const recurrentCount = static_cast<int32_t>(config.layerTypes.size()) - attentionCount;
    EDGE_LM_CHECK(static_cast<int32_t>(config.layerTypes.size()) == config.numAttentionLayers + config.numLinearAttnLayers,
        std::string(label) + " layer_types must describe every stateful attention/recurrent layer.");
    EDGE_LM_CHECK(attentionCount == config.numAttentionLayers,
        std::string(label) + " attention layer count does not match layer_types.");
    EDGE_LM_CHECK(recurrentCount == config.numLinearAttnLayers,
        std::string(label) + " recurrent layer count does not match layer_types.");
    EDGE_LM_CHECK(static_cast<int32_t>(config.kvLayerConfigs.size()) == config.numAttentionLayers,
        std::string(label) + " kv_layer_configs must describe every attention layer.");
    EDGE_LM_CHECK(config.kvSharingDonors.empty()
            || static_cast<int32_t>(config.kvSharingDonors.size()) == config.numAttentionLayers,
        std::string(label) + " kv_sharing_donors must be empty or match the attention layer count.");

    if (config.numAttentionLayers > 0)
    {
        // Snapshot byte copies and page-table rebinds preserve both supported KV storage layouts.
        EDGE_LM_CHECK(
            config.kvCacheDtype == anet_edge_lm::DataType::kHALF || config.kvCacheDtype == anet_edge_lm::DataType::kFP8,
            std::string(label) + " uses a KV dtype outside the supported context-reuse boundary (FP16 or FP8 KV).");
        int64_t const minimumActivePages
            = computeMinimumKvPoolPages(config.maxSupportedBatchSize, config.maxKVCacheCapacity);
        EDGE_LM_CHECK(config.kvPoolPages >= minimumActivePages && config.kvPoolPages <= kMAX_KV_POOL_PAGES,
            std::string(label) + " has invalid context-cache pool geometry.");
    }

    if (!config.kvSharingDonors.empty())
    {
        for (int32_t recipient = 0; recipient < config.numAttentionLayers; ++recipient)
        {
            int32_t const donor = config.kvSharingDonors[recipient];
            if (donor < 0)
            {
                continue;
            }
            EDGE_LM_CHECK(donor < config.numAttentionLayers && donor != recipient,
                std::string(label) + " has an invalid KV donor index.");
            EDGE_LM_CHECK(
                config.kvSharingDonors[donor] == -1, std::string(label) + " KV donor chains/cycles are not supported.");
            EDGE_LM_CHECK(config.kvLayerConfigs[donor].numKVHeads == config.kvLayerConfigs[recipient].numKVHeads
                    && config.kvLayerConfigs[donor].headDim == config.kvLayerConfigs[recipient].headDim,
                std::string(label) + " KV donor and recipient layouts must match.");
        }
    }

    if (config.numLinearAttnLayers > 0)
    {
        EDGE_LM_CHECK(config.recurrentStateNumHeads > 0 && config.recurrentStateHeadDim > 0
                && config.recurrentStateSize > 0 && config.convDim > 0 && config.convKernel > 0,
            std::string(label) + " has an incomplete recurrent-state schema.");
    }
    EDGE_LM_CHECK(!config.useVisionBidirectionalAttention,
        std::string(label) + " uses vision-bidirectional attention, which is not managed by the context cache.");
}

ContextCacheModelStateKind classifyBaseState(LLMEngineConfig const& config)
{
    if (config.numLinearAttnLayers == 0)
    {
        return ContextCacheModelStateKind::kAttentionOnly;
    }
    if (config.numAttentionLayers == 0)
    {
        return ContextCacheModelStateKind::kPureRecurrent;
    }
    return ContextCacheModelStateKind::kHybrid;
}

std::optional<SwaCacheConfig> getSwaCacheConfig(LLMEngineConfig const& config)
{
    if (!config.usesBoundedSwaKVCache())
    {
        return std::nullopt;
    }
    EDGE_LM_CHECK(config.kvCacheDtype == anet_edge_lm::DataType::kHALF,
        "Bounded SWA context reuse currently supports FP16 KV cache only.");
    std::optional<int32_t> windowSize;
    for (KVLayerConfig const& layer : config.kvLayerConfigs)
    {
        if (!isReducedKvCacheCapacity(layer.kvCacheCapacity, config.maxKVCacheCapacity))
        {
            continue;
        }
        EDGE_LM_CHECK(!windowSize.has_value() || *windowSize == layer.kvCacheCapacity,
            "Bounded SWA context reuse supports one engine-wide window size.");
        windowSize = layer.kvCacheCapacity;
    }
    EDGE_LM_CHECK(windowSize.has_value(), "Bounded SWA mode has no reduced-capacity layer.");
    return SwaCacheConfig{*windowSize, kSWA_REPLACEMENT_PAGES};
}

void validateSpecDeploymentTuple(DeploymentConfig const& deployment)
{
    EDGE_LM_CHECK(deployment.base.isSpecDecodeBase && deployment.draft.has_value() && deployment.specConfig.has_value()
            && deployment.draft->specDecodeType == deployment.base.specDecodeType
            && !deployment.draft->isSpecDecodeBase,
        "Speculative context-cache deployment requires matching base-role/draft-role engines and configuration.");
    validateStateContract(*deployment.draft, "draft engine");
    EDGE_LM_CHECK(deployment.specConfig->verifyTokenCount > 0 && deployment.specConfig->draftSteps > 0
            && deployment.specConfig->draftTopK > 0,
        "Speculative context reuse has invalid execution geometry.");
}

} // namespace

ContextCacheDeploymentProfile validateContextCacheDeployment(DeploymentConfig const& deployment)
{
    validateStateContract(deployment.base, "base engine");

    if (deployment.base.isDiffusionBackbone)
    {
        EDGE_LM_CHECK(deployment.base.specDecodeType == SpecDecodeMode::kNONE && !deployment.base.isSpecDecodeBase
                && !deployment.draft.has_value() && !deployment.specConfig.has_value(),
            "DiffusionGemma context reuse supports only a non-speculative prompt prefill deployment.");
        EDGE_LM_CHECK(deployment.base.numAttentionLayers > 0 && deployment.base.numLinearAttnLayers == 0,
            "DiffusionGemma context reuse supports only page-backed attention KV state.");
        return ContextCacheDeploymentProfile{ContextCacheModelStateKind::kAttentionOnly, std::nullopt, std::nullopt};
    }

    if (deployment.base.specDecodeType == SpecDecodeMode::kNONE)
    {
        EDGE_LM_CHECK(
            !deployment.base.isSpecDecodeBase && !deployment.draft.has_value() && !deployment.specConfig.has_value(),
            "Vanilla context-cache deployment requires an llm-role base and no draft/speculative configuration.");
        EDGE_LM_CHECK(deployment.base.numAttentionLayers > 0 || deployment.base.numLinearAttnLayers > 0,
            "Context-cache deployment has no stateful layers.");
        std::optional<SwaCacheConfig> const swaConfig = getSwaCacheConfig(deployment.base);
        EDGE_LM_CHECK(
            !swaConfig.has_value() || classifyBaseState(deployment.base) == ContextCacheModelStateKind::kAttentionOnly,
            "Bounded SWA context reuse supports attention-only vanilla deployments.");
        return ContextCacheDeploymentProfile{classifyBaseState(deployment.base), std::nullopt, swaConfig};
    }

    validateSpecDeploymentTuple(deployment);
    std::optional<SpecReuseContract> const contract = resolveSpecReuseContract(deployment);
    EDGE_LM_CHECK(contract.has_value(), "Speculative method has no context-reuse contract.");

    if (deployment.base.numLinearAttnLayers > 0)
    {
        EDGE_LM_CHECK(contract->ownsPagedSpecState && deployment.base.numAttentionLayers > 0,
            "Hybrid speculative context reuse requires a mode with independent draft pages "
            "and both attention and recurrent layers.");
        EDGE_LM_CHECK(deployment.draft->hasOwnKVCache && !deployment.draft->sharesTargetKV,
            "Hybrid speculative context reuse requires a draft engine with its own independent KV cache.");
        return ContextCacheDeploymentProfile{ContextCacheModelStateKind::kHybrid, *contract, std::nullopt};
    }

    EDGE_LM_CHECK(deployment.draft->numLinearAttnLayers == 0,
        "Speculative context reuse requires the draft engine to have no linear attention (recurrent) layers.");
    EDGE_LM_CHECK(deployment.base.specDecodeType != SpecDecodeMode::kMTP,
        "MTP context reuse requires a hybrid base with both attention and recurrent layers.");
    EDGE_LM_CHECK(
        deployment.base.numAttentionLayers > 0, "Speculative context reuse requires a page-backed base KV cache.");
    if (contract->ownsPagedSpecState)
    {
        EDGE_LM_CHECK(deployment.draft->numAttentionLayers > 0 && deployment.draft->hasOwnKVCache
                && !deployment.draft->sharesTargetKV,
            "Paged speculative context reuse requires a draft engine with its own independent KV cache.");
    }
    else
    {
        EDGE_LM_CHECK(deployment.draft->sharesTargetKV && !deployment.draft->hasOwnKVCache,
            "Shared-target-KV speculative context reuse requires a read-only assistant with no independent KV cache.");
    }

    return ContextCacheDeploymentProfile{ContextCacheModelStateKind::kAttentionOnly, *contract, std::nullopt};
}

} // namespace anet_edge_lm::rt
