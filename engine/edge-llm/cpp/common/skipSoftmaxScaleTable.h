#pragma once

#include <cstdint>

namespace anet_edge_llm
{
namespace rt
{

//! Element-count bound of the `skip_softmax_prefill_scale` and `skip_softmax_decode_scale` table bindings:
//! 128 flattened (seqlen_bin, S) pairs each. The exporters mirror it as SKIP_SOFTMAX_SCALE_TABLE_MAX_LEN.
constexpr int32_t kSKIP_SOFTMAX_SCALE_TABLE_MAX_LEN{256};

} // namespace rt
} // namespace anet_edge_llm
