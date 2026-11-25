#pragma once

#include "nvfp4MoeTypes.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace anet_edge_llm
{
namespace kernel
{

/// GPU-side layout builder via single-CTA kernel (~3-5 us).
/// All device pointers in `buffers` must be pre-allocated by the caller.
/// tokenSelectedExperts must contain LOCAL expert indices in [0, L).
void buildLayoutGpu(MoELayoutBuffers& buffers, int32_t const* tokenSelectedExperts, int32_t numTokens, int32_t topK,
    int32_t localNumExperts, int32_t tileSize, cudaStream_t stream);

} // namespace kernel
} // namespace anet_edge_llm
