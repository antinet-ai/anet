#include "runtime/multiDevice/backends/nccl/tensorParallelNcclResources.h"
#include "common/cudaUtils.h"
#include "runtime/multiDevice/ncclCollectiveBackend.h"
#include "testPluginLoader.h"

#include <exception>
#include <gtest/gtest.h>

using namespace anet_edge_llm;
using namespace anet_edge_llm::rt;
using namespace anet_edge_llm::test;

TEST(TensorParallelNcclResourcesTest, RegistersOwnedCommunicatorsWithPlugin)
{
    int32_t constexpr kTpSize = 2;
    int32_t const deviceCount = detectCudaDeviceCount();
    if (deviceCount < kTpSize)
    {
        GTEST_SKIP() << "NCCL plugin-resource smoke test requires " << kTpSize << " CUDA devices, found "
                     << deviceCount;
    }

    void* const pluginHandle = loadPluginLibrary();
    ASSERT_NE(pluginHandle, nullptr) << "Failed to load " << pluginLibraryPath() << ": " << pluginLoadError();

    try
    {
        NcclCollectiveBackend::load();
    }
    catch (std::exception const& e)
    {
        GTEST_SKIP() << "NCCL runtime is unavailable: " << e.what();
    }

    auto resources = createTensorParallelNcclResources(kTpSize, {0, 1}, {0, 1}, {}, true);
    ASSERT_NE(resources, nullptr);
    EXPECT_EQ(resources->type(), AllReducePathType::kNccl);
    EXPECT_TRUE(resources->registered());

    RuntimeCollectiveResources* const collectives = resources->runtimeCollectives();
    ASSERT_NE(collectives, nullptr);
    EXPECT_NE(collectives->communicatorForRank(0), nullptr);
    EXPECT_NE(collectives->communicatorForRank(1), nullptr);
}
