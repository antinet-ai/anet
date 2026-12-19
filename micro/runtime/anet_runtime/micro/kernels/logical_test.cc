#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

void TestLogicalOp(const ANET_MICRO_RUNTIMERegistration& registration, int* input1_dims_data,
                   const bool* input1_data, int* input2_dims_data,
                   const bool* input2_data, int* output_dims_data,
                   const bool* expected_output_data, bool* output_data) {
  AnetRuntimeIntArray* input1_dims = IntArrayFromInts(input1_dims_data);
  AnetRuntimeIntArray* input2_dims = IntArrayFromInts(input2_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  constexpr int inputs_size = 2;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input1_data, input1_dims),
      CreateTensor(input2_data, input2_dims),
      CreateTensor(output_data, output_dims),
  };

  int inputs_array_data[] = {2, 0, 1};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 2};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             /*builtin_data=*/nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  EXPECT_EQ(output_dims_count, 4);
  for (int i = 0; i < output_dims_count; ++i) {
    EXPECT_EQ(expected_output_data[i], output_data[i]);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(LogicalTest, LogicalOr) {
  int shape[] = {4, 1, 1, 1, 4};
  const bool input1[] = {true, false, false, true};
  const bool input2[] = {true, false, true, false};
  const bool golden[] = {true, false, true, true};
  bool output_data[4];
  anet_runtime::testing::TestLogicalOp(anet_runtime::Register_LOGICAL_OR(), shape, input1,
                                 shape, input2, shape, golden, output_data);
}

TEST(LogicalTest, BroadcastLogicalOr) {
  int input1_shape[] = {4, 1, 1, 1, 4};
  const bool input1[] = {true, false, false, true};
  int input2_shape[] = {4, 1, 1, 1, 1};
  const bool input2[] = {false};
  const bool golden[] = {true, false, false, true};
  bool output_data[4];
  anet_runtime::testing::TestLogicalOp(anet_runtime::Register_LOGICAL_OR(), input1_shape,
                                 input1, input2_shape, input2, input1_shape,
                                 golden, output_data);
}

TEST(LogicalTest, LogicalAnd) {
  int shape[] = {4, 1, 1, 1, 4};
  const bool input1[] = {true, false, false, true};
  const bool input2[] = {true, false, true, false};
  const bool golden[] = {true, false, false, false};
  bool output_data[4];
  anet_runtime::testing::TestLogicalOp(anet_runtime::Register_LOGICAL_AND(), shape, input1,
                                 shape, input2, shape, golden, output_data);
}

TEST(LogicalTest, BroadcastLogicalAnd) {
  int input1_shape[] = {4, 1, 1, 1, 4};
  const bool input1[] = {true, false, false, true};
  int input2_shape[] = {4, 1, 1, 1, 1};
  const bool input2[] = {true};
  const bool golden[] = {true, false, false, true};
  bool output_data[4];
  anet_runtime::testing::TestLogicalOp(anet_runtime::Register_LOGICAL_AND(), input1_shape,
                                 input1, input2_shape, input2, input1_shape,
                                 golden, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
