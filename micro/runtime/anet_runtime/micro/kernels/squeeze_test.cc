#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

int input_dims_data_common[] = {3, 1, 24, 1};
int output_dims_data_common[] = {1, 24};
const int32_t input_data_common[] = {1,  2,  3,  4,  5,  6,  7,  8,
                                     9,  10, 11, 12, 13, 14, 15, 16,
                                     17, 18, 19, 20, 21, 22, 23, 24};
const int32_t golden_common[] = {1,  2,  3,  4,  5,  6,  7,  8,
                                 9,  10, 11, 12, 13, 14, 15, 16,
                                 17, 18, 19, 20, 21, 22, 23, 24};
const int expected_output_size_common = 24;

void TestSqueezeOp(int* input_dims_data, const int32_t* input_data,
                   int* output_dims_data, int32_t* output_data,
                   const int32_t* golden, int expected_output_size,
                   AnetRuntimeSqueezeParams* squeeze_params) {
  AnetRuntimeIntArray* input_dims1 = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output_dims1 = IntArrayFromInts(output_dims_data);

  constexpr int inputs_size = 1;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;

  AnetRuntimeTensor tensors[tensors_size];
  tensors[0] = CreateTensor(input_data, input_dims1);
  tensors[1] = CreateTensor(output_data, output_dims1);

  int inputs_array_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 1};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = Register_SQUEEZE();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             reinterpret_cast<void*>(squeeze_params));

  const char* init_data = reinterpret_cast<const char*>(squeeze_params);
  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare(init_data));

  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < expected_output_size; ++i) {
    EXPECT_EQ(golden[i], output_data[i]);
  }

  EXPECT_TRUE(runner.ValidateTempBufferDeallocated());
}
}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(SqueezeTest, SqueezeAll) {
  int32_t output_data[24];
  AnetRuntimeSqueezeParams squeeze_params = {{}, 0};

  anet_runtime::testing::TestSqueezeOp(anet_runtime::testing::input_dims_data_common,
                                 anet_runtime::testing::input_data_common,
                                 anet_runtime::testing::output_dims_data_common,
                                 output_data, anet_runtime::testing::golden_common,
                                 anet_runtime::testing::expected_output_size_common,
                                 &squeeze_params);
}

TEST(SqueezeTest, SqueezeSelectedAxis) {
  int32_t output_data[24];
  AnetRuntimeSqueezeParams squeeze_params = {{2}, 1};
  int output_dims_data_common[] = {2, 1, 24};

  anet_runtime::testing::TestSqueezeOp(
      anet_runtime::testing::input_dims_data_common,
      anet_runtime::testing::input_data_common, output_dims_data_common, output_data,
      anet_runtime::testing::golden_common,
      anet_runtime::testing::expected_output_size_common, &squeeze_params);
}

TEST(SqueezeTest, SqueezeNegativeAxis) {
  int32_t output_data[24];
  AnetRuntimeSqueezeParams squeeze_params = {{-1, 0}, 2};

  anet_runtime::testing::TestSqueezeOp(anet_runtime::testing::input_dims_data_common,
                                 anet_runtime::testing::input_data_common,
                                 anet_runtime::testing::output_dims_data_common,
                                 output_data, anet_runtime::testing::golden_common,
                                 anet_runtime::testing::expected_output_size_common,
                                 &squeeze_params);
}

TEST(SqueezeTest, SqueezeAllDims) {
  int input_dims_data[] = {7, 1, 1, 1, 1, 1, 1, 1};
  int output_dims_data[] = {1, 1};
  const int32_t input_data[] = {3};
  const int32_t golden[] = {3};
  const int expected_output_size = 1;

  int32_t output_data[24];
  AnetRuntimeSqueezeParams squeeze_params = {{}, 0};

  anet_runtime::testing::TestSqueezeOp(input_dims_data, input_data, output_dims_data,
                                 output_data, golden, expected_output_size,
                                 &squeeze_params);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
