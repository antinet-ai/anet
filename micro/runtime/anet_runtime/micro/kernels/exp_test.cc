#include <limits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

void TestExp(int* input_dims_data, const float* input_data,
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

  const ANET_MICRO_RUNTIMERegistration registration = Register_EXP();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             /*builtin_data=*/nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
  for (int i = 0; i < output_dims_count; ++i) {
    EXPECT_NEAR(expected_output_data[i], output_data[i], 1e-5f);
  }
}
}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(ExpTest, SingleDim) {
  constexpr int kInputSize = 7;
  float output_data[kInputSize];
  int input_dims[] = {2, 1, kInputSize};
  const float input_values[kInputSize] = {0.0f,    1.0f,  -1.0f, 100.0f,
                                          -100.0f, 0.01f, -0.01f};
  float golden[kInputSize];
  for (int i = 0; i < kInputSize; ++i) {
    golden[i] = std::exp(input_values[i]);
  }

  anet_runtime::testing::TestExp(input_dims, input_values, golden, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
