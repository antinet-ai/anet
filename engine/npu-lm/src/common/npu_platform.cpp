/// \file npu_platform.cpp
/// \brief which NPU generation this host has (aie2p vs dev04)
#include "utils/npu_platform.hpp"

#if defined(ANET_NPU_LM_ENABLE_CORE)
#include "core/corelib_runtime.hpp"
#include "utils/utils.hpp"
#endif

namespace utils {

npu_platform get_device() {
#if defined(ANET_NPU_LM_ENABLE_CORE)
    static const npu_platform platform = platform_from_corelib_arch(
        anet_npu_lm::corelib::CorelibRuntime::NpuArch(get_executable_directory()));
    return platform;
#else
    return default_npu_platform();
#endif
}

std::optional<npu_platform> parse_platform(std::string_view text) {
    if (text == platform_id(npu_platform::aie2p)) return npu_platform::aie2p;
    if (text == platform_id(npu_platform::dev04)) return npu_platform::dev04;
    return std::nullopt;
}

}  // namespace utils
