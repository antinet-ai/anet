#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

void ValidateShape(AnetRuntimeTensor* tensors, const int tensor_count,
                   int32_t* output_data, const int32_t* expected_output,
                   int output_dims_count) {
  int inputs_array_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 1};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_SHAPE();
  micro::KernelRunner runner(registration, tensors, tensor_count, inputs_array,
                             outputs_array, nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_dims_count; ++i) {
    EXPECT_EQ(expected_output[i], output_data[i]);
  }
}

void TestShape(int* input_dims_data, const float* input_data,
               int* output_dims_data, const int32_t* expected_output_data,
               int32_t* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  constexpr int inputs_size = 1;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input_data, input_dims),
      CreateTensor(output_data, output_dims, true),
  };

  ValidateShape(tensors, tensors_size, output_data, expected_output_data,
                output_dims_count);
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(ShapeTest, TestShape0) {
  int input_shape[] = {1, 5};
  float input_values[] = {1, 3, 1, 3, 5};
  int output_dims[] = {1, 1};  // this is actually input_shapes shape
  int32_t expected_output_data[] = {5};
  int32_t output_data[1];

  anet_runtime::testing::TestShape(input_shape, input_values, output_dims,
                             expected_output_data, output_data);
}

TEST(ShapeTest, TestShape1) {
  int input_shape[] = {2, 4, 3};
  float input_values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  int output_dims[] = {2, 1, 1};
  int32_t expected_output_data[] = {4, 3};
  int32_t output_data[2];

  anet_runtime::testing::TestShape(input_shape, input_values, output_dims,
                             expected_output_data, output_data);
}

TEST(ShapeTest, TestShape2) {
  int input_shape[] = {2, 12, 1};
  float input_values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  int output_dims[] = {2, 1, 1};
  int32_t expected_output_data[] = {12, 1};
  int32_t output_data[2];

  anet_runtime::testing::TestShape(input_shape, input_values, output_dims,
                             expected_output_data, output_data);
}

TEST(ShapeTest, TestShape3) {
  int input_shape[] = {2, 2, 6};
  float input_values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  int output_dims[] = {2, 1, 1};
  int32_t expected_output_data[] = {2, 6};
  int32_t output_data[2];

  anet_runtime::testing::TestShape(input_shape, input_values, output_dims,
                             expected_output_data, output_data);
}

TEST(ShapeTest, TestShape4) {
  int input_shape[] = {2, 2, 2, 3};
  float input_values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  int output_dims[] = {3, 1, 1, 1};
  int32_t expected_output_data[] = {2, 2, 3};
  int32_t output_data[3];

  anet_runtime::testing::TestShape(input_shape, input_values, output_dims,
                             expected_output_data, output_data);
}

TEST(ShapeTest, TestShape5) {
  int input_shape[] = {1, 1};
  float input_values[] = {1};
  int output_dims[] = {1, 1};
  int32_t expected_output_data[] = {1};
  int32_t output_data[1];

  anet_runtime::testing::TestShape(input_shape, input_values, output_dims,
                             expected_output_data, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
