#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

template <typename T>
void ValidatePoolingGoldens(AnetRuntimeTensor* tensors, int tensors_size,
                            const ANET_MICRO_RUNTIMERegistration registration,
                            const int filter_height, const int filter_width,
                            const int stride_height, const int stride_width,
                            const T* golden, const int output_length,
                            AnetRuntimePadding padding,
                            AnetRuntimeFusedActivation activation, T* output_data) {
  int inputs_array_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 1};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  AnetRuntimePoolParams builtin_data = {padding,
                                   stride_width,
                                   stride_height,
                                   filter_width,
                                   filter_height,
                                   activation,
                                   {}};

  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             reinterpret_cast<void*>(&builtin_data));

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_length; ++i) {
    EXPECT_NEAR(golden[i], output_data[i], 1e-5f);
  }
}

void TestAveragePoolFloat(int* input_dims_data, const float* input_data,
                          const int filter_height, const int filter_width,
                          const int stride_height, const int stride_width,
                          const float* expected_output_data,
                          int* output_dims_data, AnetRuntimePadding padding,
                          AnetRuntimeFusedActivation activation,
                          float* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  constexpr int inputs_size = 1;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input_data, input_dims),
      CreateTensor(output_data, output_dims),
  };

  const ANET_MICRO_RUNTIMERegistration registration = Register_AVERAGE_POOL_2D();

  ValidatePoolingGoldens(tensors, tensors_size, registration, filter_height,
                         filter_width, stride_height, stride_width,
                         expected_output_data, output_dims_count, padding,
                         activation, output_data);
}

template <typename T>
void TestAveragePoolQuantized(
    int* input_dims_data, const T* input_data, const float input_scale,
    const int input_zero_point, const int filter_height, const int filter_width,
    const int stride_height, const int stride_width,
    const T* expected_output_data, int* output_dims_data,
    const float output_scale, const int output_zero_point,
    AnetRuntimePadding padding, AnetRuntimeFusedActivation activation, T* output_data) {
  static_assert(sizeof(T) == 1 || sizeof(T) == 2,
                "Only int8_t/int16_t data types allowed.");

  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  constexpr int inputs_size = 1;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateQuantizedTensor(input_data, input_dims, input_scale,
                            input_zero_point),
      CreateQuantizedTensor(output_data, output_dims, output_scale,
                            output_zero_point),
  };

  const ANET_MICRO_RUNTIMERegistration registration = Register_AVERAGE_POOL_2D();
  ValidatePoolingGoldens(tensors, tensors_size, registration, filter_height,
                         filter_width, stride_height, stride_width,
                         expected_output_data, output_dims_count, padding,
                         activation, output_data);
}

void TestMaxPoolFloat(int* input_dims_data, const float* input_data,
                      int filter_width, int filter_height, int stride_width,
                      int stride_height, const float* expected_output_data,
                      int* output_dims_data, AnetRuntimePadding padding,
                      AnetRuntimeFusedActivation activation, float* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  constexpr int inputs_size = 1;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input_data, input_dims),
      CreateTensor(output_data, output_dims),
  };

  const ANET_MICRO_RUNTIMERegistration registration = Register_MAX_POOL_2D();
  ValidatePoolingGoldens(tensors, tensors_size, registration, filter_height,
                         filter_width, stride_height, stride_width,
                         expected_output_data, output_dims_count, padding,
                         activation, output_data);
}

template <typename T>
void TestMaxPoolQuantized(int* input_dims_data, const T* input_data,
                          const float input_scale, const int input_zero_point,
                          const int filter_height, const int filter_width,
                          const int stride_height, const int stride_width,
                          const T* expected_output_data, int* output_dims_data,
                          const float output_scale, const int output_zero_point,
                          AnetRuntimePadding padding,
                          AnetRuntimeFusedActivation activation, T* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  constexpr int inputs_size = 1;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateQuantizedTensor(input_data, input_dims, input_scale,
                            input_zero_point),
      CreateQuantizedTensor(output_data, output_dims, output_scale,
                            output_zero_point),
  };

  const ANET_MICRO_RUNTIMERegistration registration = Register_MAX_POOL_2D();
  ValidatePoolingGoldens(tensors, tensors_size, registration, filter_height,
                         filter_width, stride_height, stride_width,
                         expected_output_data, output_dims_count, padding,
                         activation, output_data);
}

}  // namespace

}  // namespace testing
}  // namespace anet_runtime

TEST(PoolingTest, SimpleAveragePoolTestFloat) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const float input_values[] = {0, 6, 2, 4, 3, 2, 10, 7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const float golden[] = {2.75, 5.75};
  int output_shape[] = {4, 1, 1, 2, 1};
  float output_data[2];
  anet_runtime::testing::TestAveragePoolFloat(
      input_shape, input_values, filter_height, filter_width, stride_height,
      stride_width, golden, output_shape, kAnetRuntimePaddingValid, kAnetRuntimeActNone,
      output_data);
}

TEST(PoolingTest, SimpleAveragePoolTestInt8PaddingValidStride2ActNone) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int8_t input_values[] = {0, -24, 8, 16, 12, 8, -40, 28};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const int8_t golden[] = {-1, 3};
  int output_shape[] = {4, 1, 1, 2, 1};
  int8_t output_data[2];

  const float input_scale = .25;
  const int input_zero_point = 0;
  const float output_scale = .25;
  const int output_zero_point = 0;
  anet_runtime::testing::TestAveragePoolQuantized(
      input_shape, input_values, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActNone,
      output_data);
}

TEST(PoolingTest, SimpleAveragePoolTestInt8PaddingValidStride1Stride2Relu) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int8_t input_values[] = {0, -24, 8, 16, 12, 8, -40, 28};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 1;
  const int stride_height = 2;
  const int8_t golden[] = {0, 0, 3};
  int output_shape[] = {4, 1, 1, 3, 1};
  int8_t output_data[3];

  const float input_scale = .25;
  const int input_zero_point = 0;
  const float output_scale = .25;
  const int output_zero_point = 0;
  anet_runtime::testing::TestAveragePoolQuantized(
      input_shape, input_values, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActRelu,
      output_data);
}

TEST(PoolingTest,
     SimpleAveragePoolTestInt8PaddingValidStride2Stride1ReluN1To1) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int8_t input_values[] = {0, -24, 8, 16, 12, 8, -40, 28};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 1;
  const int8_t golden[] = {-1, 3};
  int output_shape[] = {4, 1, 1, 2, 1};
  int8_t output_data[2];

  const float input_scale = .25;
  const int input_zero_point = 0;
  const float output_scale = .25;
  const int output_zero_point = 0;
  anet_runtime::testing::TestAveragePoolQuantized(
      input_shape, input_values, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActReluN1To1,
      output_data);
}

TEST(PoolingTest, SimpleAveragePoolTestInt8PaddingValidStride2Relu6) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int8_t input_values[] = {12, -24, 32, 16, 12, 8, 40, 28};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const int8_t golden[] = {2, 24};
  int output_shape[] = {4, 1, 1, 2, 1};
  int8_t output_data[2];

  const float input_scale = .25;
  const int input_zero_point = 0;
  const float output_scale = .25;
  const int output_zero_point = 0;
  anet_runtime::testing::TestAveragePoolQuantized(
      input_shape, input_values, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActRelu6,
      output_data);
}

TEST(PoolingTest, SimpleAveragePoolTestInt8PaddingSameStride1ActNone) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int8_t input_values[] = {12, -24, 32, 16, 12, 8, 40, 28};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 1;
  const int stride_height = 1;
  const int8_t golden[] = {2, 14, 29, 22, 10, 24, 34, 28};
  int output_shape[] = {4, 1, 2, 4, 1};
  int8_t output_data[8];

  const float input_scale = .25;
  const int input_zero_point = 0;
  const float output_scale = .25;
  const int output_zero_point = 0;
  anet_runtime::testing::TestAveragePoolQuantized(
      input_shape, input_values, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActNone,
      output_data);
}

TEST(PoolingTest, SimpleAveragePoolTestInt16PaddingValidStride2ActNone) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int16_t input_values[] = {0, -24, 8, 16, 12, 8, -40, 28};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const int16_t golden[] = {-1, 3};
  int output_shape[] = {4, 1, 1, 2, 1};
  int16_t output_data[2];

  const float input_scale = .25;
  const int input_zero_point = 0;
  const float output_scale = .25;
  const int output_zero_point = 0;
  anet_runtime::testing::TestAveragePoolQuantized(
      input_shape, input_values, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActNone,
      output_data);
}

TEST(PoolingTest, SimpleAveragePoolTestInt16PaddingValidStride1Stride2Relu) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int16_t input_values[] = {0, -24, 8, 16, 12, 8, -40, 28};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 1;
  const int stride_height = 2;
  const int16_t golden[] = {0, 0, 3};
  int output_shape[] = {4, 1, 1, 3, 1};
  int16_t output_data[3];

  const float input_scale = .25;
  const int input_zero_point = 0;
  const float output_scale = .25;
  const int output_zero_point = 0;
  anet_runtime::testing::TestAveragePoolQuantized(
      input_shape, input_values, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActRelu,
      output_data);
}

TEST(PoolingTest,
     SimpleAveragePoolTestInt16PaddingValidStride2Stride1ReluN1To1) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int16_t input_values[] = {0, -24, 8, 16, 12, 8, -40, 28};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 1;
  const int16_t golden[] = {-1, 3};
  int output_shape[] = {4, 1, 1, 2, 1};
  int16_t output_data[2];

  const float input_scale = .25;
  const int input_zero_point = 0;
  const float output_scale = .25;
  const int output_zero_point = 0;
  anet_runtime::testing::TestAveragePoolQuantized(
      input_shape, input_values, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActReluN1To1,
      output_data);
}

TEST(PoolingTest, SimpleAveragePoolTestInt16PaddingValidStride2Relu6) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int16_t input_values[] = {12, -24, 32, 16, 12, 8, 40, 28};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const int16_t golden[] = {2, 24};
  int output_shape[] = {4, 1, 1, 2, 1};
  int16_t output_data[2];

  const float input_scale = .25;
  const int input_zero_point = 0;
  const float output_scale = .25;
  const int output_zero_point = 0;
  anet_runtime::testing::TestAveragePoolQuantized(
      input_shape, input_values, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActRelu6,
      output_data);
}

TEST(PoolingTest, SimpleAveragePoolTestInt16PaddingSameStride1ActNone) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int16_t input_values[] = {12, -24, 32, 16, 12, 8, 40, 28};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 1;
  const int stride_height = 1;
  const int16_t golden[] = {2, 14, 29, 22, 10, 24, 34, 28};
  int output_shape[] = {4, 1, 2, 4, 1};
  int16_t output_data[8];

  const float input_scale = .25;
  const int input_zero_point = 0;
  const float output_scale = .25;
  const int output_zero_point = 0;
  anet_runtime::testing::TestAveragePoolQuantized(
      input_shape, input_values, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActNone,
      output_data);
}

TEST(PoolingTest, SimpleMaxPoolTestFloat) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const float input_values[] = {0, 6, 2, 4, 3, 2, 10, 7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const float golden[] = {6, 10};
  int output_shape[] = {4, 1, 1, 2, 1};
  float output_data[2];
  anet_runtime::testing::TestMaxPoolFloat(input_shape, input_values, filter_height,
                                    filter_width, stride_height, stride_width,
                                    golden, output_shape, kAnetRuntimePaddingValid,
                                    kAnetRuntimeActNone, output_data);
}

TEST(PoolingTest, SimpleMaxPoolTestFloatRelu) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const float input_values[] = {-1, -6, 2, 4, -3, -2, 10.5, 7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const float golden[] = {0, 10.5};
  int output_shape[] = {4, 1, 1, 2, 1};
  float output_data[2];
  anet_runtime::testing::TestMaxPoolFloat(input_shape, input_values, filter_height,
                                    filter_width, stride_height, stride_width,
                                    golden, output_shape, kAnetRuntimePaddingValid,
                                    kAnetRuntimeActRelu, output_data);
}

TEST(PoolingTest, SimpleMaxPoolTestFloatReluN1To1) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const float input_values1[] = {-2.75, -6, 0.2, 0.4, -3, -2, -0.3, 0.7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const float golden1[] = {-1.0, 0.7};
  int output_shape[] = {4, 1, 1, 2, 1};
  float output_data[2];
  anet_runtime::testing::TestMaxPoolFloat(input_shape, input_values1, filter_height,
                                    filter_width, stride_height, stride_width,
                                    golden1, output_shape, kAnetRuntimePaddingValid,
                                    kAnetRuntimeActReluN1To1, output_data);

  const float input_values2[] = {-2.75, -6, -2, -4, -3, -2, 10, -7};
  const float golden2[] = {-1.0, 1.0};
  anet_runtime::testing::TestMaxPoolFloat(input_shape, input_values2, filter_height,
                                    filter_width, stride_height, stride_width,
                                    golden2, output_shape, kAnetRuntimePaddingValid,
                                    kAnetRuntimeActReluN1To1, output_data);
}

TEST(PoolingTest, SimpleMaxPoolTestFloatRelu6) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const float input_values1[] = {-1.5, -6, 12, 4, -3, -2, 10, 7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const float golden1[] = {0, 6};
  int output_shape[] = {4, 1, 1, 2, 1};
  float output_data[2];
  anet_runtime::testing::TestMaxPoolFloat(input_shape, input_values1, filter_height,
                                    filter_width, stride_height, stride_width,
                                    golden1, output_shape, kAnetRuntimePaddingValid,
                                    kAnetRuntimeActRelu6, output_data);

  const float input_values2[] = {0, 4.5, 12, 4, 3, 2, 10, 7};
  const float golden2[] = {4.5, 6};
  anet_runtime::testing::TestMaxPoolFloat(input_shape, input_values2, filter_height,
                                    filter_width, stride_height, stride_width,
                                    golden2, output_shape, kAnetRuntimePaddingValid,
                                    kAnetRuntimeActRelu6, output_data);
}

TEST(PoolingTest, SimpleMaxPoolTestPaddingSameStride1) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const float input_values[] = {0, 6, 2, 4, 3, 2, 10, 7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 1;
  const int stride_height = 1;
  const float golden[] = {6, 10, 10, 7, 3, 10, 10, 7};
  int output_shape[] = {4, 1, 2, 4, 1};
  float output_data[8];
  anet_runtime::testing::TestMaxPoolFloat(input_shape, input_values, filter_height,
                                    filter_width, stride_height, stride_width,
                                    golden, output_shape, kAnetRuntimePaddingSame,
                                    kAnetRuntimeActNone, output_data);
}

TEST(PoolingTest, SimpleMaxPoolTestPaddingValidStride1) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const float input_values[] = {0, 6, 2, 4, 3, 2, 10, 7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 1;
  const int stride_height = 1;
  const float golden[] = {6, 10, 10};
  int output_shape[] = {4, 1, 1, 3, 1};
  float output_data[8];
  anet_runtime::testing::TestMaxPoolFloat(input_shape, input_values, filter_height,
                                    filter_width, stride_height, stride_width,
                                    golden, output_shape, kAnetRuntimePaddingValid,
                                    kAnetRuntimeActNone, output_data);
}

TEST(PoolingTest, SimpleMaxPoolTestInt8ActNone) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int8_t input_values1[] = {0, 6, 2, 4, 3, 2, 10, 7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const int8_t golden1[] = {6, 10};
  int output_shape[] = {4, 1, 1, 2, 1};
  int8_t output_data[2];

  const float input_scale = 1.0;
  const int input_zero_point = 0;
  const float output_scale = 1.0;
  const int output_zero_point = 0;
  anet_runtime::testing::TestMaxPoolQuantized(
      input_shape, input_values1, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden1, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActNone,
      output_data);
}

TEST(PoolingTest, MaxPoolTestInt8ActRelu) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int8_t input_values1[] = {-3, -12, 4, 8, -6, -4, 20, 14};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const int8_t golden1[] = {0, 20};
  int output_shape[] = {4, 1, 1, 2, 1};
  int8_t output_data[2];

  const float input_scale = 0.5;
  const int input_zero_point = 0;
  const float output_scale = 0.5;
  const int output_zero_point = 0;
  anet_runtime::testing::TestMaxPoolQuantized(
      input_shape, input_values1, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden1, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActRelu,
      output_data);
}

TEST(PoolingTest, MaxPoolTestInt8ActReluN1To1) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int8_t input_values1[] = {-2, -6, -2, -4, -3, -2, 10, 7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const int8_t golden1[] = {-1, 1};
  int output_shape[] = {4, 1, 1, 2, 1};
  int8_t output_data[2];

  const float input_scale = 1.0;
  const int input_zero_point = 0;
  const float output_scale = 1.0;
  const int output_zero_point = 0;
  anet_runtime::testing::TestMaxPoolQuantized(
      input_shape, input_values1, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden1, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActReluN1To1,
      output_data);
}

TEST(PoolingTest, MaxPoolTestInt8ActRelu6) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int8_t input_values1[] = {0, -6, 12, 4, -3, -2, 10, 7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const int8_t golden1[] = {0, 6};
  int output_shape[] = {4, 1, 1, 2, 1};
  int8_t output_data[2];

  const float input_scale = 1.0;
  const int input_zero_point = 0;
  const float output_scale = 1.0;
  const int output_zero_point = 0;
  anet_runtime::testing::TestMaxPoolQuantized(
      input_shape, input_values1, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden1, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActRelu6,
      output_data);
}

TEST(PoolingTest, SimpleMaxPoolTestInt16ActNone) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int16_t input_values1[] = {0, 6, 2, 4, 3, 2, 10, 7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const int16_t golden1[] = {6, 10};
  int output_shape[] = {4, 1, 1, 2, 1};
  int16_t output_data[2];

  const float input_scale = 1.0;
  const int input_zero_point = 0;
  const float output_scale = 1.0;
  const int output_zero_point = 0;
  anet_runtime::testing::TestMaxPoolQuantized(
      input_shape, input_values1, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden1, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActNone,
      output_data);
}

TEST(PoolingTest, MaxPoolTestInt16ActRelu) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int16_t input_values1[] = {-3, -12, 4, 8, -6, -4, 20, 14};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const int16_t golden1[] = {0, 20};
  int output_shape[] = {4, 1, 1, 2, 1};
  int16_t output_data[2];

  const float input_scale = 0.5;
  const int input_zero_point = 0;
  const float output_scale = 0.5;
  const int output_zero_point = 0;
  anet_runtime::testing::TestMaxPoolQuantized(
      input_shape, input_values1, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden1, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActRelu,
      output_data);
}

TEST(PoolingTest, MaxPoolTestInt16ActReluN1To1) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int16_t input_values1[] = {-2, -6, -2, -4, -3, -2, 10, 7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const int16_t golden1[] = {-1, 1};
  int output_shape[] = {4, 1, 1, 2, 1};
  int16_t output_data[2];

  const float input_scale = 1.0;
  const int input_zero_point = 0;
  const float output_scale = 1.0;
  const int output_zero_point = 0;
  anet_runtime::testing::TestMaxPoolQuantized(
      input_shape, input_values1, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden1, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActReluN1To1,
      output_data);
}

TEST(PoolingTest, MaxPoolTestInt16ActRelu6) {
  int input_shape[] = {4, 1, 2, 4, 1};
  const int16_t input_values1[] = {0, -6, 12, 4, -3, -2, 10, 7};
  const int filter_width = 2;
  const int filter_height = 2;
  const int stride_width = 2;
  const int stride_height = 2;
  const int16_t golden1[] = {0, 6};
  int output_shape[] = {4, 1, 1, 2, 1};
  int16_t output_data[2];

  const float input_scale = 1.0;
  const int input_zero_point = 0;
  const float output_scale = 1.0;
  const int output_zero_point = 0;
  anet_runtime::testing::TestMaxPoolQuantized(
      input_shape, input_values1, input_scale, input_zero_point, filter_height,
      filter_width, stride_height, stride_width, golden1, output_shape,
      output_scale, output_zero_point, kAnetRuntimePaddingValid, kAnetRuntimeActRelu6,
      output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
