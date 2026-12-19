#include "common/checkMacros.h"
#include "runtime/deviceFailure.h"

#include <gtest/gtest.h>

#include <stdexcept>

using namespace anet_edge_lm;

// Given the exceptions a failing CUDA_CHECK and CUDA_DRIVER_CHECK throw, and those a failing EDGE_LM_CHECK and
//       check::check throw
// When each is classified
// Then the first two are CUDA call failures and the other two are not
TEST(DeviceFailureTest, CudaCheckFailuresAreCudaCallFailures)
{
    // 1 for a CUDA call failure, 0 for another runtime_error, -1 when nothing was thrown.
    auto const classify = [](auto const& throwing) {
        try
        {
            throwing();
        }
        catch (std::runtime_error const& error)
        {
            return rt::isCudaCallFailure(error) ? 1 : 0;
        }
        return -1;
    };
    EXPECT_EQ(classify([] { CUDA_CHECK(cudaErrorInvalidValue); }), 1);
    EXPECT_EQ(classify([] { CUDA_DRIVER_CHECK(CUDA_ERROR_INVALID_VALUE); }), 1);
    EXPECT_EQ(classify([] { EDGE_LM_CHECK(false, "CUDA runtime error in a message"); }), 0);
    EXPECT_EQ(classify([] { check::check(false, "a host-side failure"); }), 0);
}
