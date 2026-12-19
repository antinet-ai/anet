#pragma once

#include "common/dataType.h"

#include <cstdint>

namespace anet_edge_lm
{

//! Compile and load an XQA JIT kernel variant for direct runner unit tests.
bool loadXQAJitKernelForTest(int32_t smVersion, anet_edge_lm::DataType dataType, anet_edge_lm::DataType kvDataType,
    int32_t headSize, int32_t numQHeads, int32_t numKVHeads, bool slidingWindow, bool specDecode,
    int32_t tokensPerPage = 0, bool contiguousQuerySwa = false);

} // namespace anet_edge_lm
