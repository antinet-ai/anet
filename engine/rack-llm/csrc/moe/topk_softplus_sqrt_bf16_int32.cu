// SPDX-License-Identifier: Apache-2.0
//
// Fused softplus-sqrt topk launcher: gating_output=bfloat16,
// topk_indices=int32.

#include "topk_softplus_sqrt_kernels.cuh"

namespace anet_rack_llm::moe {

ANET_RACK_LLM_TOPK_SOFTPLUS_SQRT_INSTANTIATE(int, __nv_bfloat16, int64_t)
ANET_RACK_LLM_TOPK_SOFTPLUS_SQRT_INSTANTIATE(int, __nv_bfloat16, int)

}  // namespace anet_rack_llm::moe
