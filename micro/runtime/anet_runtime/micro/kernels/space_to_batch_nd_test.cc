#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

constexpr int kBasicInputOutputSize = 16;
int basic_input_dims[] = {4, 1, 4, 4, 1};
const float basic_input[kBasicInputOutputSize] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
int basic_block_shape_dims[] = {1, 2};
const int32_t basic_block_shape[] = {2, 2};
int basic_crops_dims[] = {1, 4};
const int32_t basic_crops[] = {0, 0, 0, 0};
int basic_output_dims[] = {4, 4, 2, 2, 1};
const float basic_golden[kBasicInputOutputSize] = {1, 3, 9,  11, 2, 4, 10, 12,
                                                   5, 7, 13, 15, 6, 8, 14, 16};

template <typename T>
AnetRuntimeStatus ValidateSpaceToBatchNdGoldens(AnetRuntimeTensor* tensors,
                                           int tensors_size, const T* golden,
                                           T* output, int output_size) {
  int inputs_array_data[] = {3, 0, 1, 2};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 3};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = Register_SPACE_TO_BATCH_ND();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, nullptr);

  ANET_RUNTIME_ENSURE_STATUS(runner.InitAndPrepare());
  ANET_RUNTIME_ENSURE_STATUS(runner.Invoke());

  for (int i = 0; i < output_size; ++i) {
    // TODO(b/158102673): workaround for not having fatal test assertions.
    EXPECT_EQ(golden[i], output[i]);
    if (golden[i] != output[i]) {
      return kAnetRuntimeError;
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus TestSpaceToBatchNdFloat(
    int* input_dims_data, const float* input_data, int* block_shape_dims_data,
    const int32_t* block_shape_data, int* crops_dims_data,
    const int32_t* crops_data, int* output_dims_data, const float* golden,
    float* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* block_shape_dims = IntArrayFromInts(block_shape_dims_data);
  AnetRuntimeIntArray* crops_dims = IntArrayFromInts(crops_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input_data, input_dims),
      CreateTensor(block_shape_data, block_shape_dims),
      CreateTensor(crops_data, crops_dims),
      CreateTensor(output_data, output_dims),
  };

  return ValidateSpaceToBatchNdGoldens(tensors, tensors_size, golden,
                                       output_data, ElementCount(*output_dims));
}

template <typename T>
AnetRuntimeStatus TestSpaceToBatchNdQuantized(
    int* input_dims_data, const float* input_data, T* input_quantized,
    float input_scale, int input_zero_point, int* block_shape_dims_data,
    const int32_t* block_shape_data, int* crops_dims_data,
    const int32_t* crops_data, int* output_dims_data, const float* golden,
    T* golden_quantized, float output_scale, int output_zero_point,
    T* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* block_shape_dims = IntArrayFromInts(block_shape_dims_data);
  AnetRuntimeIntArray* crops_dims = IntArrayFromInts(crops_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      anet_runtime::testing::CreateQuantizedTensor(input_data, input_quantized,
                                             input_dims, input_scale,
                                             input_zero_point),
      anet_runtime::testing::CreateTensor(block_shape_data, block_shape_dims),
      anet_runtime::testing::CreateTensor(crops_data, crops_dims),
      anet_runtime::testing::CreateQuantizedTensor(output_data, output_dims,
                                             output_scale, output_zero_point),
  };
  anet_runtime::Quantize(golden, golden_quantized, ElementCount(*output_dims),
                   output_scale, output_zero_point);

  return ValidateSpaceToBatchNdGoldens(tensors, tensors_size, golden_quantized,
                                       output_data, ElementCount(*output_dims));
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(SpaceToBatchNdTest, SpaceToBatchBasicFloat) {
  float output[anet_runtime::testing::kBasicInputOutputSize];
  EXPECT_EQ(
      kAnetRuntimeOk,
      anet_runtime::testing::TestSpaceToBatchNdFloat(
          anet_runtime::testing::basic_input_dims, anet_runtime::testing::basic_input,
          anet_runtime::testing::basic_block_shape_dims,
          anet_runtime::testing::basic_block_shape, anet_runtime::testing::basic_crops_dims,
          anet_runtime::testing::basic_crops, anet_runtime::testing::basic_output_dims,
          anet_runtime::testing::basic_golden, output));
}

TEST(SpaceToBatchNdTest, SpaceToBatchBasicInt8) {
  int8_t output[anet_runtime::testing::kBasicInputOutputSize];
  int8_t input_quantized[anet_runtime::testing::kBasicInputOutputSize];
  int8_t golden_quantized[anet_runtime::testing::kBasicInputOutputSize];
  EXPECT_EQ(
      kAnetRuntimeOk,
      anet_runtime::testing::TestSpaceToBatchNdQuantized(
          anet_runtime::testing::basic_input_dims, anet_runtime::testing::basic_input,
          input_quantized, 1.0f, 0, anet_runtime::testing::basic_block_shape_dims,
          anet_runtime::testing::basic_block_shape, anet_runtime::testing::basic_crops_dims,
          anet_runtime::testing::basic_crops, anet_runtime::testing::basic_output_dims,
          anet_runtime::testing::basic_golden, golden_quantized, 1.0f, 0, output));
}

TEST(SpaceToBatchNdTest, SpaceToBatchPaddingInt8NonZeroZeroPoint) {
  // Padded elements must be real zero, which is the output zero point.
  int input_dims[] = {4, 1, 5, 2, 1};
  const float input[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  int block_shape_dims[] = {1, 2};
  const int32_t block_shape[] = {3, 2};
  int paddings_dims[] = {2, 2, 2};
  const int32_t paddings[] = {1, 0, 2, 0};
  int output_dims[] = {4, 6, 2, 2, 1};
  const float golden[] = {0, 0, 0, 5, 0, 0, 0, 6, 0, 1, 0, 7,
                          0, 2, 0, 8, 0, 3, 0, 9, 0, 4, 0, 10};
  int8_t output[24];
  int8_t input_quantized[10];
  int8_t golden_quantized[24];
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::testing::TestSpaceToBatchNdQuantized(
                input_dims, input, input_quantized, 1.0f, -128,
                block_shape_dims, block_shape, paddings_dims, paddings,
                output_dims, golden, golden_quantized, 1.0f, -128, output));
}

ANET_RUNTIME_MICRO_TESTS_MAIN
