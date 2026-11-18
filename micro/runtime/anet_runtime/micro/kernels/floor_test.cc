#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

void TestFloor(int* input_dims_data, const float* input_data,
               const float* expected_output_data, int* output_dims_data,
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

  int inputs_array_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 1};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = Register_FLOOR();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, /*builtin_data=*/nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_dims_count; ++i) {
    EXPECT_NEAR(expected_output_data[i], output_data[i], 1e-5f);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(FloorTest, FloorOpSingleDimFloat32) {
  int dims[] = {1, 2};
  const float input[] = {8.5f, 0.0f};
  const float golden[] = {8, 0};
  float output_data[2];
  anet_runtime::testing::TestFloor(dims, input, golden, dims, output_data);
}

TEST(FloorTest, FloorOpMultiDimFloat32) {
  int dims[] = {4, 2, 1, 1, 5};
  const float input[] = {0.0001f,  8.0001f,  0.9999f,  9.9999f,  0.5f,
                         -0.0001f, -8.0001f, -0.9999f, -9.9999f, -0.5f};
  const float golden[] = {0.0f,  8.0f,  0.0f,  9.0f,   0.0f,
                          -1.0f, -9.0f, -1.0f, -10.0f, -1.0f};
  float output_data[10];
  anet_runtime::testing::TestFloor(dims, input, golden, dims, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
