#ifndef ANET_RUNTIME_MICRO_KERNELS_TESTDATA_CONV_TEST_DATA_H_
#define ANET_RUNTIME_MICRO_KERNELS_TESTDATA_CONV_TEST_DATA_H_

#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
extern const int8_t kConvInput1x32x32x3[];
extern const int8_t kConvFilter8x3x3x3[];
extern const int32_t kConvBiasQuantized8[];
extern const int8_t kConvGoldenOutput1x16x16x8[];

// Kernel Conv Test Cases: Int8Filter1x3x3x1ShouldMatchGolden
extern const int8_t kConvInput1x4x4x1[];
extern const int8_t kConvInput1x5x5x1[];
extern const int8_t kConvFilter1x3x3x1[];
extern const int32_t kConvZeroBias[];
extern const int8_t kConvGoldenOutput4x4InputPaddingSame2x2[];
extern const int8_t kConvGoldenOutput5x5InputPaddingSame3x3[];

}  // namespace micro

using micro::kConvBiasQuantized8;
using micro::kConvFilter1x3x3x1;
using micro::kConvFilter8x3x3x3;
using micro::kConvGoldenOutput1x16x16x8;
using micro::kConvGoldenOutput4x4InputPaddingSame2x2;
using micro::kConvGoldenOutput5x5InputPaddingSame3x3;
using micro::kConvInput1x32x32x3;
using micro::kConvInput1x4x4x1;
using micro::kConvInput1x5x5x1;
using micro::kConvZeroBias;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_TESTDATA_CONV_TEST_DATA_H_
