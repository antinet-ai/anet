#pragma once
#include "benchLogger.h"
#include <anet_edge_llm/common/bindingNames.h>
#include <anet_edge_llm/common/checkMacros.h>
#include <anet_edge_llm/common/cudaUtils.h>
#include <anet_edge_llm/common/logger.h>
#include <anet_edge_llm/common/tensor.h>
#include <anet_edge_llm/kernels/speculative/ddtreeKernels.h>
#include <anet_edge_llm/kernels/speculative/dflashRuntimeKernels.h>
#include <anet_edge_llm/runtime/config/deploymentConfig.h>
#include <anet_edge_llm/runtime/exec/tensorMap.h>
#include <anet_edge_llm/runtime/hybridCacheManager.h>
#include <anet_edge_llm/runtime/llmRuntimeUtils.h>
#include <anet_edge_llm/runtime/state/pipelineIO.h>
#include <anet_edge_llm/runtime/state/sharedResources.h>

#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>

namespace anet_edge_llm
{
namespace exampleUtils
{
//! Output capacity for prefill plus one complete round of the resolved deployment.
inline int64_t fixedRoundOutputBudget(rt::DeploymentConfig const& deployment, int32_t forcedAcceptanceLength)
{
    int64_t const perRound
        = forcedAcceptanceLength > 0 ? forcedAcceptanceLength : deployment.maxAcceptedTokensPerRound();
    return (deployment.base.isDiffusionBackbone ? 0 : 1) + perRound;
}

//! Exact synthetic token workload; seed controls both input generation and sampling.
inline rt::LLMGenerationRequest makeSyntheticBenchRequest(
    int32_t batchSize, int32_t inputLength, int32_t vocabSize, uint64_t seed)
{
    if (batchSize <= 0 || inputLength <= 0 || vocabSize <= 0)
    {
        throw std::invalid_argument("Synthetic workload dimensions must be positive");
    }
    rt::LLMGenerationRequest request{};
    request.temperature = 0.0F;
    request.topP = 1.0F;
    request.topK = 1;
    request.applyChatTemplate = false;
    request.requests.resize(batchSize);
    request.preTokenizedInputIds.resize(batchSize);
    std::mt19937_64 generator(seed);
    for (auto& tokens : request.preTokenizedInputIds)
    {
        tokens.resize(inputLength);
        for (auto& token : tokens)
        {
            token = static_cast<int32_t>(generator() % static_cast<uint64_t>(vocabSize));
        }
    }
    request.samplingSeed = seed;
    return request;
}

//! Reject cache/stop policies that would invalidate the declared repeated workload.
inline void prepareBenchRequest(rt::LLMGenerationRequest& request, int64_t outputBudget, bool ignoreEos,
    bool fixedRound, std::optional<uint64_t> seed)
{
    for (auto& sequence : request.requests)
    {
        if (fixedRound && !sequence.stopStrings.empty())
        {
            throw std::invalid_argument("fixed_round does not support stop strings");
        }
        sequence.contextCacheLookupPolicy = rt::ContextCacheLookupPolicy::kBypass;
        if (seed)
        {
            sequence.samplingSeed = *seed;
        }
    }
    request.maxGenerateLength = outputBudget;
    request.ignoreEos = ignoreEos;
    request.contextCacheLookupPolicy = rt::ContextCacheLookupPolicy::kBypass;
    if (seed)
    {
        request.samplingSeed = *seed;
    }
}
} // namespace exampleUtils
} // namespace anet_edge_llm
