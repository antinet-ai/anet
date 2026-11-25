#include "kernels/qsaIndexer/qsaIndexerJitCompiler.h"
#include "common/cudaUtils.h"
#include "kernels/PluginJitKernels/pluginJitCubin.h"
#include "kernels/PluginJitKernels/pluginJitDigest.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace anet_edge_llm
{
namespace
{

bool hasCudaDevice()
{
    int32_t deviceCount = 0;
    return cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0;
}

} // namespace

TEST(QsaIndexerJitCompiler, KeyValidation)
{
    QsaIndexerJitKey key;
    key.sm = 110;
    EXPECT_TRUE(canCompileQsaIndexerJitKernel(key));
    key.dataType = QsaIndexerJitDataType::kBF16;
    EXPECT_TRUE(canCompileQsaIndexerJitKernel(key));

    QsaIndexerJitKey badSm = key;
    badSm.sm = 0;
    EXPECT_FALSE(canCompileQsaIndexerJitKernel(badSm));

    QsaIndexerJitKey badDataType = key;
    badDataType.dataType = static_cast<QsaIndexerJitDataType>(2);
    EXPECT_FALSE(canCompileQsaIndexerJitKernel(badDataType));
}

//! The kernels are arch-generic; NVRTC-compile both dtype variants for whatever device is
//! present and require a native (non-empty ELF) cubin carrying its digest, mirroring the
//! production contract.
TEST(QsaIndexerJitCompiler, CompilesBothDataTypesForCurrentDevice)
{
    if (!hasCudaDevice())
    {
        GTEST_SKIP() << "No CUDA device available";
    }

    for (QsaIndexerJitDataType const dataType : {QsaIndexerJitDataType::kHALF, QsaIndexerJitDataType::kBF16})
    {
        QsaIndexerJitKey key;
        key.sm = getSMVersion();
        key.dataType = dataType;
        QsaIndexerJitKernel const kernel = compileQsaIndexerJitKernel(key);
        EXPECT_TRUE(kernel.key == key);
        EXPECT_TRUE(isNativeCubin(kernel.cubin.data(), kernel.cubin.size()))
            << "dtype " << static_cast<uint32_t>(dataType);
        EXPECT_EQ(kernel.digest, computePluginJitDigest(key, kernel.cubin.data(), kernel.cubin.size()));
    }
}

} // namespace anet_edge_llm
