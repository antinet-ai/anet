#include "runtime/config/inferenceDims.h"

#include "common/checkMacros.h"

#include <algorithm>
#include <sstream>

namespace anet_edge_lm
{
namespace rt
{

std::string_view dimName(int64_t InferenceDims::* member)
{
    for (auto const& [ptr, name] : detail::kDimNames)
    {
        if (ptr == member)
        {
            return name;
        }
    }
    return {};
}

std::string toString(InferenceDims const& dims)
{
    std::ostringstream ss;
    ss << "{batch=" << dims.batch << ", seq_len=" << dims.seqLen << ", kv_len=" << dims.kvLen
       << ", select_len=" << dims.selectLen << ", attn_seq_len=" << dims.attnMaskSeqLen
       << ", rope_batch=" << dims.ropeBatch << ", packed_mask_len=" << dims.packedMaskLen
       << ", context_mask_selector_len=" << dims.contextMaskSelectorLen << ", start_index_len=" << dims.startIndexLen
       << ", execution_phase_len=" << dims.executionPhaseLen << ", spec_verify_layout_len=" << dims.specVerifyLayoutLen
       << ", skip_softmax_prefill_scale_len=" << dims.skipSoftmaxPrefillScaleLen
       << ", skip_softmax_decode_scale_len=" << dims.skipSoftmaxDecodeScaleLen
       << ", swa_kv_cache_mode_len=" << dims.swaKVCacheModeLen << ", query_offset_len=" << dims.queryOffsetLen
       << ", context_sequence_count=" << dims.contextSequenceCount << "}";
    return ss.str();
}

ExecutionPhase executionPhase(InferenceDims const& dims)
{
    EDGE_LM_CHECK(isExecutionPhaseExtent(dims.executionPhaseLen), "Invalid execution phase extent");
    return static_cast<ExecutionPhase>(dims.executionPhaseLen);
}

int64_t InferenceDims::* firstInvalidMember(
    InferenceDims const& dims, std::vector<int64_t InferenceDims::*> const& referenced)
{
    for (auto member : referenced)
    {
        bool const zeroAllowed
            = std::find(detail::kZeroAllowedMembers.begin(), detail::kZeroAllowedMembers.end(), member)
            != detail::kZeroAllowedMembers.end();
        bool const invalid = zeroAllowed ? (dims.*member < 0) : (dims.*member <= 0);
        if (invalid)
        {
            return member;
        }
    }
    return nullptr;
}

} // namespace rt
} // namespace anet_edge_lm
