#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

void TestRound(int* input_dims_data, const float* input_data,
               const float* expected_output_data, float* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(input_dims_data);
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

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_ROUND();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_dims_count; ++i) {
    EXPECT_NEAR(expected_output_data[i], output_data[i], 1e-5f);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(RoundTest, SingleDim) {
  int input_dims[] = {1, 6};
  const float input_data[] = {8.5, 0.0, 3.5, 4.2, -3.5, -4.5};
  const float golden[] = {8, 0, 4, 4, -4, -4};
  float output_data[6];
  anet_runtime::testing::TestRound(input_dims, input_data, golden, output_data);
}

TEST(RoundTest, MultiDims) {
  int input_dims[] = {4, 2, 1, 1, 6};
  const float input_data[] = {0.0001,  8.0001,  0.9999,  9.9999, 0.5,  -0.0001,
                              -8.0001, -0.9999, -9.9999, -0.5,   -2.5, 1.5};
  const float golden[] = {0, 8, 1, 10, 0, 0, -8, -1, -10, -0, -2, 2};
  float output_data[12];
  anet_runtime::testing::TestRound(input_dims, input_data, golden, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
