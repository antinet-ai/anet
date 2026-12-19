#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

void TestNegFloat(int* input_dims_data, const float* input_data,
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

  const ANET_MICRO_RUNTIMERegistration registration = Register_NEG();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             /*builtin_data=*/nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  EXPECT_EQ(expected_output_data[0], output_data[0]);
  for (int i = 0; i < output_dims_count; ++i) {
    EXPECT_EQ(expected_output_data[i], output_data[i]);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(NegTest, NegOpSingleFloat) {
  int dims[] = {1, 2};
  const float input_data[] = {8.5, 0.0};
  const float golden[] = {-8.5, 0.0};
  float output_data[2];

  anet_runtime::testing::TestNegFloat(dims, input_data, golden, dims, output_data);
}

TEST(NegTest, NegOpFloat) {
  int dims[] = {2, 2, 3};
  const float input_data[] = {-2.0f, -1.0f, 0.f, 1.0f, 2.0f, 3.0f};
  const float golden[] = {2.0f, 1.0f, -0.f, -1.0f, -2.0f, -3.0f};
  float output_data[6];

  anet_runtime::testing::TestNegFloat(dims, input_data, golden, dims, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
