#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

void ValidateArgMinMaxGoldens(AnetRuntimeTensor* tensors, int tensors_size,
                              const int32_t* golden, int32_t* output,
                              int output_size, bool using_min) {
  int inputs_array_data[] = {2, 0, 1};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 2};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration =
      using_min ? Register_ARG_MIN() : Register_ARG_MAX();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             /*builtin_data=*/nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_size; ++i) {
    EXPECT_EQ(golden[i], output[i]);
  }
}

void TestArgMinMaxFloat(int* input_dims_data, const float* input_values,
                        int* axis_dims_data, const int32_t* axis_values,
                        int* output_dims_data, int32_t* output,
                        const int32_t* goldens, bool using_min) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* axis_dims = IntArrayFromInts(axis_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  constexpr int inputs_size = 2;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input_values, input_dims),
      CreateTensor(axis_values, axis_dims),
      CreateTensor(output, output_dims),
  };

  ValidateArgMinMaxGoldens(tensors, tensors_size, goldens, output,
                           output_dims_count, using_min);
}

template <typename T>
void TestArgMinMaxQuantized(int* input_dims_data, const float* input_values,
                            T* input_quantized, float input_scale,
                            int input_zero_point, int* axis_dims_data,
                            const int32_t* axis_values, int* output_dims_data,
                            int32_t* output, const int32_t* goldens,
                            bool using_min) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* axis_dims = IntArrayFromInts(axis_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  constexpr int inputs_size = 2;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateQuantizedTensor(input_values, input_quantized, input_dims,
                            input_scale, input_zero_point),
      CreateTensor(axis_values, axis_dims),
      CreateTensor(output, output_dims),
  };

  ValidateArgMinMaxGoldens(tensors, tensors_size, goldens, output,
                           output_dims_count, using_min);
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(ArgMinMaxTest, GetMaxArgFloat) {
  int32_t output_data[1];
  int input_dims[] = {4, 1, 1, 1, 4};
  const float input_values[] = {0.1, 0.9, 0.7, 0.3};
  int axis_dims[] = {3, 1, 1, 1};
  const int32_t axis_values[] = {3};
  int output_dims[] = {3, 1, 1, 1};
  const int32_t goldens[] = {1};

  anet_runtime::testing::TestArgMinMaxFloat(input_dims, input_values, axis_dims,
                                      axis_values, output_dims, output_data,
                                      goldens, false);
}

TEST(ArgMinMaxTest, GetMinArgFloat) {
  int32_t output_data[1];
  int input_dims[] = {4, 1, 1, 1, 4};
  const float input_values[] = {0.1, 0.9, 0.7, 0.3};
  int axis_dims[] = {3, 1, 1, 1};
  const int32_t axis_values[] = {3};
  int output_dims[] = {3, 1, 1, 1};
  const int32_t goldens[] = {0};

  anet_runtime::testing::TestArgMinMaxFloat(input_dims, input_values, axis_dims,
                                      axis_values, output_dims, output_data,
                                      goldens, true);
}

TEST(ArgMinMaxTest, GetMaxArgInt8) {
  int32_t output_data[1];
  const int input_size = 4;
  int input_dims[] = {4, 1, 1, 1, input_size};
  const float input_values[] = {1, 9, 7, 3};
  int axis_dims[] = {3, 1, 1, 1};
  const int32_t axis_values[] = {3};
  int output_dims[] = {3, 1, 1, 1};
  const int32_t goldens[] = {1};

  float input_scale = 0.5;
  int input_zero_point = -9;
  int8_t input_quantized[input_size];

  anet_runtime::testing::TestArgMinMaxQuantized(
      input_dims, input_values, input_quantized, input_scale, input_zero_point,
      axis_dims, axis_values, output_dims, output_data, goldens, false);
}

TEST(ArgMinMaxTest, GetMinArgInt8) {
  int32_t output_data[1];
  const int input_size = 4;
  int input_dims[] = {4, 1, 1, 1, input_size};
  const float input_values[] = {1, 9, 7, 3};
  int axis_dims[] = {3, 1, 1, 1};
  const int32_t axis_values[] = {3};
  int output_dims[] = {3, 1, 1, 1};
  const int32_t goldens[] = {0};

  float input_scale = 0.5;
  int input_zero_point = -9;
  int8_t input_quantized[input_size];

  anet_runtime::testing::TestArgMinMaxQuantized(
      input_dims, input_values, input_quantized, input_scale, input_zero_point,
      axis_dims, axis_values, output_dims, output_data, goldens, true);
}

TEST(ArgMinMaxTest, GetMaxArgMulDimensions) {
  int32_t output_data[2];
  const int input_size = 8;
  int input_dims[] = {4, 1, 1, 2, 4};
  const float input_values[] = {1, 2, 7, 8, 1, 9, 7, 3};
  int axis_dims[] = {3, 1, 1, 1};
  const int32_t axis_values[] = {3};
  int output_dims[] = {3, 1, 1, 2};
  const int32_t goldens[] = {3, 1};

  float input_scale = 0.5;
  int input_zero_point = -9;
  int8_t input_quantized[input_size];

  anet_runtime::testing::TestArgMinMaxQuantized(
      input_dims, input_values, input_quantized, input_scale, input_zero_point,
      axis_dims, axis_values, output_dims, output_data, goldens, false);
}

TEST(ArgMinMaxTest, GetMinArgMulDimensions) {
  int32_t output_data[2];
  const int input_size = 8;
  int input_dims[] = {4, 1, 1, 2, 4};
  const float input_values[] = {1, 2, 7, 8, 1, 9, 7, 3};
  int axis_dims[] = {3, 1, 1, 1};
  const int32_t axis_values[] = {3};
  int output_dims[] = {3, 1, 1, 2};
  const int32_t goldens[] = {0, 0};

  float input_scale = 0.5;
  int input_zero_point = -9;
  int8_t input_quantized[input_size];

  anet_runtime::testing::TestArgMinMaxQuantized(
      input_dims, input_values, input_quantized, input_scale, input_zero_point,
      axis_dims, axis_values, output_dims, output_data, goldens, true);
}

TEST(ArgMinMaxTest, GetMaxArgNegativeAxis) {
  const int input_size = 8;
  const int output_size = 4;
  int input_dims[] = {4, 1, 1, 2, 4};
  const float input_values[] = {1, 2, 7, 8, 1, 9, 7, 3};
  int axis_dims[] = {3, 1, 1, 1};
  const int32_t axis_values[] = {-2};
  int output_dims[] = {3, 1, 1, 4};
  const int32_t goldens[] = {0, 1, 0, 0};

  float input_scale = 0.5;
  int input_zero_point = -9;
  int32_t output_data[output_size];
  int8_t input_quantized[input_size];

  anet_runtime::testing::TestArgMinMaxQuantized(
      input_dims, input_values, input_quantized, input_scale, input_zero_point,
      axis_dims, axis_values, output_dims, output_data, goldens, false);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
