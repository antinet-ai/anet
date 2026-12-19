#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

template <typename T>
void TestZerosLike(int* input_dims_data, const T* input_data,
                   const T* expected_output_data, T* output_data) {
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

  const ANET_MICRO_RUNTIMERegistration registration = Register_ZEROS_LIKE();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             /*builtin_data=*/nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_dims_count; ++i) {
    EXPECT_EQ(expected_output_data[i], output_data[i]);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(ZerosLikeTest, TestZerosLikeFloat) {
  float output_data[6];
  int input_dims[] = {2, 2, 3};
  const float input_values[] = {-2.0, -1.0, 0.0, 1.0, 2.0, 3.0};
  const float golden[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  anet_runtime::testing::TestZerosLike<float>(input_dims, input_values, golden,
                                        output_data);
}

TEST(ZerosLikeTest, TestZerosLikeInt8) {
  int8_t output_data[6];
  int input_dims[] = {3, 1, 2, 3};
  const int8_t input_values[] = {-2, -1, 0, 1, 2, 3};
  const int8_t golden[] = {0, 0, 0, 0, 0, 0};
  anet_runtime::testing::TestZerosLike<int8_t>(input_dims, input_values, golden,
                                         output_data);
}

TEST(ZerosLikeTest, TestZerosLikeInt32) {
  int32_t output_data[4];
  int input_dims[] = {4, 1, 2, 2, 1};
  const int32_t input_values[] = {-2, -1, 0, 3};
  const int32_t golden[] = {0, 0, 0, 0};
  anet_runtime::testing::TestZerosLike<int32_t>(input_dims, input_values, golden,
                                          output_data);
}

TEST(ZerosLikeTest, TestZerosLikeInt64) {
  int64_t output_data[4];
  int input_dims[] = {4, 1, 2, 2, 1};
  const int64_t input_values[] = {-2, -1, 0, 3};
  const int64_t golden[] = {0, 0, 0, 0};
  anet_runtime::testing::TestZerosLike<int64_t>(input_dims, input_values, golden,
                                          output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
