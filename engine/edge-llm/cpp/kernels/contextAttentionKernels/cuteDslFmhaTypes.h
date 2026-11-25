#pragma once

namespace anet_edge_llm
{

//! Mask contracts implemented by the CuTe DSL context FMHA backends.
enum class CuteDslFMHAV2MaskType
{
    kCAUSAL,
    kSLIDING_CAUSAL,
    kPADDING,
    kVISION_BLOCK
};

//! Shared spelling used by the Blackwell FMHA backend.
using CuteDslFMHAMaskType = CuteDslFMHAV2MaskType;

} // namespace anet_edge_llm
