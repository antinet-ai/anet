#include "signal/micro/kernels/energy_flexbuffers_generated_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

AnetRuntimeStatus TestEnergy(int* input_dims_data, const int16_t* input_data,
                        int* output_dims_data, const uint32_t* golden,
                        const unsigned char* flexbuffers_data,
                        const unsigned int flexbuffers_data_size,
                        uint32_t* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_len = ElementCount(*output_dims);
  constexpr int kInputsSize = 1;
  constexpr int kOutputsSize = 1;
  constexpr int kTensorsSize = kInputsSize + kOutputsSize;
  AnetRuntimeTensor tensors[kTensorsSize] = {
      CreateTensor(input_data, input_dims),
      CreateTensor(output_data, output_dims),
  };

  int inputs_array_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 1};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration* registration = anet_micro_runtime_signal::Register_ENERGY();
  micro::KernelRunner runner(*registration, tensors, kTensorsSize, inputs_array,
                             outputs_array,
                             /*builtin_data=*/nullptr);

  // AnetRuntime uses a char* for the raw bytes whereas flexbuffers use an unsigned
  // char*. This small discrepancy results in compiler warnings unless we
  // reinterpret_cast right before passing in the flexbuffer bytes to the
  // KernelRunner.
  AnetRuntimeStatus status = runner.InitAndPrepare(
      reinterpret_cast<const char*>(flexbuffers_data), flexbuffers_data_size);
  if (status != kAnetRuntimeOk) {
    return status;
  }

  status = runner.Invoke();
  if (status != kAnetRuntimeOk) {
    return status;
  }

  for (int i = 0; i < output_len; ++i) {
    EXPECT_EQ(golden[i], output_data[i]);
  }
  return kAnetRuntimeOk;
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(EnergyTest, EnergyTestMiddle) {
  int input_shape[] = {1, 16};
  int output_shape[] = {1, 8};
  const int16_t input[] = {1, 2,  3,  4,  5,  6,  7,  8,
                           9, 10, 11, 12, 13, 14, 15, 16};
  const uint32_t golden[] = {0, 0, 61, 113, 0, 0, 0, 0};
  uint32_t output[8];
  memset(output, 0xAB, sizeof(output));
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::TestEnergy(
                           input_shape, input, output_shape, golden,
                           g_gen_data_start_index_2_end_index_4,
                           g_gen_data_size_start_index_2_end_index_4, output));
}

TEST(EnergyTest, EnergyTestStart) {
  int input_shape[] = {1, 16};
  int output_shape[] = {1, 8};
  const int16_t input[] = {1, 2,  3,  4,  5,  6,  7,  8,
                           9, 10, 11, 12, 13, 14, 15, 16};
  const uint32_t golden[] = {5, 25, 61, 113, 0, 0, 0, 0};
  uint32_t output[8];
  memset(output, 0xAB, sizeof(output));
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::TestEnergy(
                           input_shape, input, output_shape, golden,
                           g_gen_data_start_index_0_end_index_4,
                           g_gen_data_size_start_index_0_end_index_4, output));
}

TEST(EnergyTest, EnergyTestEnd) {
  int input_shape[] = {1, 16};
  int output_shape[] = {1, 8};
  const int16_t input[] = {1, 2,  3,  4,  5,  6,  7,  8,
                           9, 10, 11, 12, 13, 14, 15, 16};
  const uint32_t golden[] = {0, 0, 0, 0, 181, 265, 365, 481};
  uint32_t output[8];
  memset(output, 0xAB, sizeof(output));
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::TestEnergy(
                           input_shape, input, output_shape, golden,
                           g_gen_data_start_index_4_end_index_8,
                           g_gen_data_size_start_index_4_end_index_8, output));
}

TEST(EnergyTest, EnergyTestInt16MinNoOverflow) {
  int input_shape[] = {1, 16};
  int output_shape[] = {1, 8};
  const int16_t input[] = {1, 2, 3, 4, -32768, -32768, 7,  8,
                           9, 0, 0, 0, 0,      0,      15, 16};
  const uint32_t golden[] = {0, 0, 2147483648U, 113, 0, 0, 0, 0};
  uint32_t output[8];
  memset(output, 0xAB, sizeof(output));
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::TestEnergy(
                           input_shape, input, output_shape, golden,
                           g_gen_data_start_index_2_end_index_4,
                           g_gen_data_size_start_index_2_end_index_4, output));
}

TEST(EnergyTest, EnergyTestClampsOutOfRangeBounds) {
  int input_shape[] = {1, 8};
  int output_shape[] = {1, 4};
  const int16_t input[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const uint32_t golden[] = {0, 0, 0, 0};
  uint32_t output[4];
  memset(output, 0xAB, sizeof(output));
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::TestEnergy(
                           input_shape, input, output_shape, golden,
                           g_gen_data_start_index_4_end_index_8,
                           g_gen_data_size_start_index_4_end_index_8, output));
}

ANET_RUNTIME_MICRO_TESTS_MAIN
