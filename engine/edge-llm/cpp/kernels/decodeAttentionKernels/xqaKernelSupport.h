#pragma once

#include "common/dataType.h"

#include <cstdint>

namespace anet_edge_llm
{

//! \brief Check if a given configuration can produce a valid XQA JIT kernel.
//! \note Pure: no NVRTC or CUDA driver dependency, so the runtime links it as well as the plugin.
bool canCompileXQAKernel(int32_t numQHeads, int32_t numKVHeads, int32_t headSize, int32_t smVersion,
    anet_edge_llm::DataType dataType, anet_edge_llm::DataType kvDataType) noexcept;

} // namespace anet_edge_llm
