/// \file qwen38_core_backend.hpp
/// \brief The ryzenai-corelib backend for Qwen3.8-27B text
/// \note Compiled only when ANET_NPU_LM_ENABLE_CORE is on.
#pragma once

#include "AutoModel/model_backend.hpp"

#include <cstdint>

namespace anet_npu_lm::qwen38 {

/// \note The model's own context, the most corelib pages it to; corelib
///       rounds a context up to whole 4096-row pages.
inline constexpr std::uint32_t kCoreContextLimit = 262144;

inline anet_npu_lm::backend::BackendTraits core_traits() {
    anet_npu_lm::backend::BackendTraits traits;
    traits.needs_npu_xclbin = false;
    traits.supports_preemption = false;
    traits.max_context_length = kCoreContextLimit;
    return traits;
}

anet_npu_lm::backend::BackendFactory core_factory();

}  // namespace anet_npu_lm::qwen38
