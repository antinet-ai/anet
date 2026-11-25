#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace anet_edge_llm::kernel
{

//! Fill all per-round random streams in one launch. Seeds and absolute
//! positions identify logical requests, so compaction cannot perturb them.
void launchRequestStableSpecUniforms(uint64_t const* requestSeeds, uint64_t const* nextAbsolutePositions,
    float* proposalUniforms, float* acceptUniforms, int32_t batchSize, int32_t proposalLen, cudaStream_t stream);

} // namespace anet_edge_llm::kernel
