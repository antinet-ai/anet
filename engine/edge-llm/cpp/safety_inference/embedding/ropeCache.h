#pragma once

#include "safety_inference/runtime/resources/runtimeResource.h"

namespace anet_edge_llm::safety
{

struct RopeCacheSpec
{
    int32_t contextLength{0};
    int32_t rotaryDimension{0};
    float theta{0.0F};
    float scale{1.0F};
};

SafetyStatus initializeRopeCache(RopeCacheSpec const& spec, RuntimeMemoryView upload, RuntimeMemoryView destination,
    cudaStream_t stream, cudaEvent_t completion) noexcept;

} // namespace anet_edge_llm::safety
