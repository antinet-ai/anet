#include <type_traits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

constexpr float kTolerance = 1e-5;

constexpr int kOutputDimsCount = 4;

struct L2Pool2DTestParams {
  AnetRuntimePadding padding = kAnetRuntimePaddingValid;
  int stride_width = 2;
  int stride_height = 2;
  int filter_width = 2;
  int filter_height = 2;
  AnetRuntimeFusedActivation activation = kAnetRuntimeActNone;
  float compare_tolerance = kTolerance;
  //  output_dims_data is a AnetRuntimeIntArray
  int output_dims_data[kOutputDimsCount + 1] = {kOutputDimsCount, 0, 0, 0, 0};
};

void ExecuteL2Pool2DTest(const L2Pool2DTestParams& params,
                         AnetRuntimeTensor* tensors, int tensors_count) {
  int kInputArrayData[] = {1, 0};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(kInputArrayData);
  int kOutputArrayData[] = {1, 1};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(kOutputArrayData);

  AnetRuntimePoolParams op_params = {};
  op_params.activation = params.activation;
  op_params.filter_height = params.filter_height;
  op_params.filter_width = params.filter_width;
  op_params.padding = params.padding;
  op_params.stride_height = params.stride_height;
  op_params.stride_width = params.stride_width;

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_L2_POOL_2D();
  micro::KernelRunner runner(registration, tensors, tensors_count, inputs_array,
                             outputs_array, static_cast<void*>(&op_params));

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
}

template <typename T>
void TestL2Pool2D(L2Pool2DTestParams& params, int* input_dims_data,
                  const T* input_data, int* expected_dims_data,
                  const T* expected_data, T* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* expected_dims = IntArrayFromInts(expected_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(params.output_dims_data);
  const int expected_count = ElementCount(*expected_dims);

  AnetRuntimeTensor tensors[] = {
      CreateTensor(input_data, input_dims),
      CreateTensor(output_data, output_dims),
  };
  constexpr int tensors_count = std::extent<decltype(tensors)>::value;
  ExecuteL2Pool2DTest(params, tensors, tensors_count);

  for (int i = 0; i < expected_count; i++) {
    EXPECT_NEAR(expected_data[i], output_data[i], params.compare_tolerance);
  }
  for (int i = 0; i < expected_dims->size; i++) {
    // output dims will have been relocated during prepare phase,
    // so use the tensor dims pointer.
    EXPECT_EQ(expected_dims->data[i], tensors[1].dims->data[i]);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(L2Pool2dTest, FloatPoolingOpTestL2Pool) {
  int kInputDims[] = {4, 1, 2, 4, 1};
  constexpr float kInput[] = {
      0, 6, 2,  4,  //
      3, 2, 10, 7,  //
  };
  int kExpectDims[] = {4, 1, 1, 2, 1};
  constexpr float kExpect[] = {3.5, 6.5};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];
  anet_runtime::testing::L2Pool2DTestParams params;

  anet_runtime::testing::TestL2Pool2D(params, kInputDims, kInput, kExpectDims,
                                kExpect, output_data);
}

TEST(L2Pool2dTest, FloatPoolingOpTestL2PoolActivationRelu) {
  int kInputDims[] = {4, 1, 2, 4, 1};
  constexpr float kInput[] = {
      -1, -6, 2,  4,  //
      -3, -2, 10, 7,  //
  };
  int kExpectDims[] = {4, 1, 1, 2, 1};
  constexpr float kExpect[] = {3.53553, 6.5};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];
  anet_runtime::testing::L2Pool2DTestParams params;
  params.activation = kAnetRuntimeActRelu;

  anet_runtime::testing::TestL2Pool2D(params, kInputDims, kInput, kExpectDims,
                                kExpect, output_data);
}

TEST(L2Pool2dTest, FloatPoolingOpTestL2PoolActivationRelu1) {
  int kInputDims[] = {4, 1, 2, 4, 1};
  constexpr float kInput[] = {
      -0.1, -0.6, 2,  4,  //
      -0.3, -0.2, 10, 7,  //
  };
  int kExpectDims[] = {4, 1, 1, 2, 1};
  constexpr float kExpect[] = {0.353553, 1.0};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];
  anet_runtime::testing::L2Pool2DTestParams params;
  params.activation = kAnetRuntimeActReluN1To1;

  anet_runtime::testing::TestL2Pool2D(params, kInputDims, kInput, kExpectDims,
                                kExpect, output_data);
}

TEST(L2Pool2dTest, FloatPoolingOpTestL2PoolActivationRelu6) {
  int kInputDims[] = {4, 1, 2, 4, 1};
  constexpr float kInput[] = {
      -0.1, -0.6, 2,  4,  //
      -0.3, -0.2, 10, 7,  //
  };
  int kExpectDims[] = {4, 1, 1, 2, 1};
  constexpr float kExpect[] = {0.353553, 6.0};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];
  anet_runtime::testing::L2Pool2DTestParams params;
  params.activation = kAnetRuntimeActRelu6;

  anet_runtime::testing::TestL2Pool2D(params, kInputDims, kInput, kExpectDims,
                                kExpect, output_data);
}

TEST(L2Pool2dTest, FloatPoolingOpTestL2PoolPaddingSame) {
  int kInputDims[] = {4, 1, 2, 4, 1};
  constexpr float kInput[] = {
      0, 6, 2,  4,  //
      3, 2, 10, 7,  //
  };
  int kExpectDims[] = {4, 1, 1, 2, 1};
  constexpr float kExpect[] = {3.5, 6.5};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];
  anet_runtime::testing::L2Pool2DTestParams params;
  params.padding = kAnetRuntimePaddingSame;

  anet_runtime::testing::TestL2Pool2D(params, kInputDims, kInput, kExpectDims,
                                kExpect, output_data);
}

TEST(L2Pool2dTest, FloatPoolingOpTestL2PoolPaddingSameStride1) {
  int kInputDims[] = {4, 1, 2, 4, 1};
  constexpr float kInput[] = {
      0, 6, 2,  4,  //
      3, 2, 10, 7,  //
  };
  int kExpectDims[] = {4, 1, 2, 4, 1};
  constexpr float kExpect[] = {3.5,     6.0,    6.5,     5.70088,
                               2.54951, 7.2111, 8.63134, 7.0};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];
  anet_runtime::testing::L2Pool2DTestParams params;
  params.padding = kAnetRuntimePaddingSame;
  params.compare_tolerance = 1e-4;
  params.stride_width = 1;
  params.stride_height = 1;

  anet_runtime::testing::TestL2Pool2D(params, kInputDims, kInput, kExpectDims,
                                kExpect, output_data);
}

TEST(L2Pool2dTest, FloatPoolingOpTestL2PoolPaddingValidStride1) {
  int kInputDims[] = {4, 1, 2, 4, 1};
  constexpr float kInput[] = {
      0, 6, 2,  4,  //
      3, 2, 10, 7,  //
  };
  int kExpectDims[] = {4, 1, 1, 3, 1};
  constexpr float kExpect[] = {3.5, 6.0, 6.5};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];
  anet_runtime::testing::L2Pool2DTestParams params;
  params.stride_width = 1;
  params.stride_height = 1;

  anet_runtime::testing::TestL2Pool2D(params, kInputDims, kInput, kExpectDims,
                                kExpect, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
