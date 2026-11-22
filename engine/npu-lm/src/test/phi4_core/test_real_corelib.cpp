#include "core/corelib_api.hpp"
#include "core/corelib_runtime.hpp"
#include "test_support.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>

int main() {
    const char* configured = std::getenv("ANET_NPU_LM_CORE_CORELIB_PATH");
    if (configured == nullptr || *configured == '\0') {
        std::cout << "SKIP: ANET_NPU_LM_CORE_CORELIB_PATH is unset\n";
        return 77;
    }

    try {
        const auto api = anet_npu_lm::corelib::CorelibApi::Load(
            anet_npu_lm::corelib::CorelibApi::ResolveLibraryPath(
                std::filesystem::current_path()));
        const auto version = api->runtime_version();
        // The pin this build was compiled against, not a literal: the
        // point is that the DLL on this box is the one AnetNpuLm was
        // built for, whichever that is.
        TEST_REQUIRE(version.major == RYZENAI_CORELIB_VERSION_MAJOR &&
                     version.minor == RYZENAI_CORELIB_VERSION_MINOR &&
                     version.patch == RYZENAI_CORELIB_VERSION_PATCH);
#define ANET_NPU_LM_ASSERT_CORELIB_SYMBOL(member, symbol) TEST_REQUIRE(api->functions().member != nullptr);
        ANET_NPU_LM_CORELIB_FUNCTIONS(ANET_NPU_LM_ASSERT_CORELIB_SYMBOL)
#undef ANET_NPU_LM_ASSERT_CORELIB_SYMBOL
        auto runtime = anet_npu_lm::corelib::CorelibRuntime::CreateForTest(api);
        runtime.reset();
        anet_npu_lm::corelib::CorelibRuntime::ShutdownProcess();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
