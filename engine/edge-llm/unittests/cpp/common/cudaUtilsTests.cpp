#include "common/cudaUtils.h"
#include <cuda_runtime.h>
#include <gtest/gtest.h>

using namespace anet_edge_llm;

//! getDeviceMultiProcessorCount() must match a direct attribute query of the
//! current device and always be a usable persistent-grid size (>= 1).
//! The second call exercises the warm process cache path and must return
//! the same value.
TEST(CudaUtilsTest, MultiProcessorCountMatchesDeviceAttribute)
{
    int device = -1;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    int expected = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&expected, cudaDevAttrMultiProcessorCount, device), cudaSuccess);

    int32_t const cold = getDeviceMultiProcessorCount();
    EXPECT_EQ(cold, expected);
    EXPECT_GE(cold, 1);
    EXPECT_EQ(getDeviceMultiProcessorCount(), expected); // cached path
}
