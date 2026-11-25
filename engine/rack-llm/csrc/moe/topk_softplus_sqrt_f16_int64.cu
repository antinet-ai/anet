// SPDX-License-Identifier: Apache-2.0
//
// Fused softplus-sqrt topk launcher: gating_output=half, topk_indices=int64.

#include "topk_softplus_sqrt_kernels.cuh"

namespace anet_rack_llm::moe {

ANET_RACK_LLM_TOPK_SOFTPLUS_SQRT_INSTANTIATE(int64_t, __half, int64_t)
ANET_RACK_LLM_TOPK_SOFTPLUS_SQRT_INSTANTIATE(int64_t, __half, int)

}  // namespace anet_rack_llm::moe
