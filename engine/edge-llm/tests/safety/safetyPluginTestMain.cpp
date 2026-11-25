#include "safety_inference/kernels/safetyAttentionModules.h"
#include "safety_inference/plugins/safetyAttentionPlugin.h"

#include <cstring>
#include <gtest/gtest.h>

namespace
{
class GpuEnvironment : public testing::Environment
{
public:
    void SetUp() override
    {
        auto const* tests = testing::UnitTest::GetInstance();
        bool gpuTests = false;
        for (int i = 0; i < tests->total_test_suite_count(); ++i)
        {
            auto const* suite = tests->GetTestSuite(i);
            if (std::strncmp(suite->name(), "SafetyGpu", 9) == 0 && suite->should_run())
            {
                gpuTests = true;
            }
        }
        if (!gpuTests)
        {
            return;
        }
        ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
        CUdevice device{};
        ASSERT_EQ(cuDeviceGet(&device, 0), CUDA_SUCCESS);
#if CUDA_VERSION >= 13000
        ASSERT_EQ(cuCtxCreate(&mContext, nullptr, 0, device), CUDA_SUCCESS);
#else
        ASSERT_EQ(cuCtxCreate(&mContext, 0, device), CUDA_SUCCESS);
#endif
        ASSERT_EQ(mModules.load(), CUDA_SUCCESS);
        mReady = true;
    }

    void TearDown() override
    {
        if (mReady)
        {
            EXPECT_EQ(mModules.release(), CUDA_SUCCESS);
            EXPECT_EQ(cuCtxDestroy(mContext), CUDA_SUCCESS);
        }
    }

private:
    anet_edge_llm::safety::SafetyAttentionModules mModules;
    anet_edge_llm::safety::SafetyAttentionModuleScope mScope{mModules};
    CUcontext mContext{};
    bool mReady{};
};
} // namespace

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    testing::AddGlobalTestEnvironment(new GpuEnvironment);
    return RUN_ALL_TESTS();
}
