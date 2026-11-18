#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

const int flat_size_simple = 4;
const float scale_simple = 0.01;
int dims_simple[] = {4, 1, 2, 2, 1};
const float input1_simple[] = {-0.8, 0.2, 0.9, 0.7};
const float input2_simple[] = {0.6, 0.4, 0.9, 0.8};
const float golden_simple[] = {-0.48, 0.08, 0.81, 0.56};
const float golden_simple_relu[] = {0.0, 0.08, 0.81, 0.56};

const int flat_size_broadcast = 6;
const float input_scale_broadcast = 0.05f;
const float output_scale_broadcast = 0.01f;
int dims_broadcast[] = {4, 1, 3, 1, 2};
int dims_scalar_broadcast[] = {1, 1};
const float input1_broadcast[] = {-2.0, 0.2, 0.7, 0.8, 1.1, 2.0};
const float input2_broadcast[] = {0.1};
const float golden_broadcast[] = {-0.2, 0.02, 0.07, 0.08, 0.11, 0.2};
const float golden_broadcast_relu[] = {0, 0.02, 0.07, 0.08, 0.11, 0.2};

template <typename T>
void ValidateMulGoldens(AnetRuntimeTensor* tensors, int tensors_size,
                        AnetRuntimeFusedActivation activation, const T* golden,
                        int output_len, float tolerance, T* output) {
  AnetRuntimeMulParams builtin_data = {activation};

  int inputs_array_data[] = {2, 0, 1};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 2};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_MUL();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             reinterpret_cast<void*>(&builtin_data));

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_len; i++) {
    EXPECT_NEAR(golden[i], output[i], tolerance);
  }
}

void TestMulFloat(int* input1_dims_data, const float* input1_data,
                  int* input2_dims_data, const float* input2_data,
                  int* output_dims_data, const float* golden,
                  float* output_data, AnetRuntimeFusedActivation activation) {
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

  ValidateMulGoldens(tensors, tensors_size, activation, golden,
                     output_dims_count, 1e-5, output_data);
}

template <typename T>
void TestMulQuantized(int* input1_dims_data, const float* input1_data,
                      T* input1_quantized, int* input2_dims_data,
                      const float* input2_data, T* input2_quantized,
                      const float input_scale, const int input_zero_point,
                      int* output_dims_data, const float* golden,
                      T* golden_quantized, const float output_scale,
                      const int output_zero_point, T* output_data,
                      AnetRuntimeFusedActivation activation) {
  AnetRuntimeIntArray* input1_dims = IntArrayFromInts(input1_dims_data);
  AnetRuntimeIntArray* input2_dims = IntArrayFromInts(input2_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  constexpr int inputs_size = 2;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateQuantizedTensor(input1_data, input1_quantized, input1_dims,
                            input_scale, input_zero_point),
      CreateQuantizedTensor(input2_data, input2_quantized, input2_dims,
                            input_scale, input_zero_point),
      CreateQuantizedTensor(output_data, output_dims, output_scale,
                            output_zero_point)};

  Quantize(golden, golden_quantized, output_dims_count, output_scale,
           output_zero_point);

  ValidateMulGoldens(tensors, tensors_size, activation, golden_quantized,
                     output_dims_count, 1.0f, output_data);
}

}  // namespace

}  // namespace testing
}  // namespace anet_runtime

TEST(MulTest, SimpleFloatNoActivationShouldMatchGolden) {
  float output_data[anet_runtime::testing::flat_size_simple];

  anet_runtime::testing::TestMulFloat(
      anet_runtime::testing::dims_simple, anet_runtime::testing::input1_simple,
      anet_runtime::testing::dims_simple, anet_runtime::testing::input2_simple,
      anet_runtime::testing::dims_simple, anet_runtime::testing::golden_simple, output_data,
      kAnetRuntimeActNone);
}

TEST(MulTest, SimpleFloatReluShouldMatchGolden) {
  float output_data[anet_runtime::testing::flat_size_simple];

  anet_runtime::testing::TestMulFloat(
      anet_runtime::testing::dims_simple, anet_runtime::testing::input1_simple,
      anet_runtime::testing::dims_simple, anet_runtime::testing::input2_simple,
      anet_runtime::testing::dims_simple, anet_runtime::testing::golden_simple_relu,
      output_data, kAnetRuntimeActRelu);
}

TEST(MulTest, SimpleInt8NoActivationShouldMatchGolden) {
  int8_t input1_quantized[anet_runtime::testing::flat_size_simple];
  int8_t input2_quantized[anet_runtime::testing::flat_size_simple];
  int8_t golden_quantized[anet_runtime::testing::flat_size_simple];
  int8_t output_data[anet_runtime::testing::flat_size_simple];

  anet_runtime::testing::TestMulQuantized(
      anet_runtime::testing::dims_simple, anet_runtime::testing::input1_simple,
      input1_quantized, anet_runtime::testing::dims_simple,
      anet_runtime::testing::input2_simple, input2_quantized,
      anet_runtime::testing::scale_simple, 0, anet_runtime::testing::dims_simple,
      anet_runtime::testing::golden_simple, golden_quantized,
      anet_runtime::testing::scale_simple, 0, output_data, kAnetRuntimeActNone);
}

TEST(MulTest, SimpleInt16NoActivationShouldMatchGolden) {
  int16_t input1_quantized[anet_runtime::testing::flat_size_simple];
  int16_t input2_quantized[anet_runtime::testing::flat_size_simple];
  int16_t golden_quantized[anet_runtime::testing::flat_size_simple];
  int16_t output_data[anet_runtime::testing::flat_size_simple];

  anet_runtime::testing::TestMulQuantized(
      anet_runtime::testing::dims_simple, anet_runtime::testing::input1_simple,
      input1_quantized, anet_runtime::testing::dims_simple,
      anet_runtime::testing::input2_simple, input2_quantized,
      anet_runtime::testing::scale_simple, 0, anet_runtime::testing::dims_simple,
      anet_runtime::testing::golden_simple, golden_quantized,
      anet_runtime::testing::scale_simple, 0, output_data, kAnetRuntimeActNone);
}

TEST(MulTest, BroadcastFloatNoActivationShouldMatchGolden) {
  float output_data[anet_runtime::testing::flat_size_broadcast];

  anet_runtime::testing::TestMulFloat(
      anet_runtime::testing::dims_broadcast, anet_runtime::testing::input1_broadcast,
      anet_runtime::testing::dims_scalar_broadcast, anet_runtime::testing::input2_broadcast,
      anet_runtime::testing::dims_broadcast, anet_runtime::testing::golden_broadcast,
      output_data, kAnetRuntimeActNone);
}

TEST(MulTest, BroadcastFloatReluShouldMatchGolden) {
  float output_data[anet_runtime::testing::flat_size_broadcast];

  anet_runtime::testing::TestMulFloat(
      anet_runtime::testing::dims_broadcast, anet_runtime::testing::input1_broadcast,
      anet_runtime::testing::dims_scalar_broadcast, anet_runtime::testing::input2_broadcast,
      anet_runtime::testing::dims_broadcast, anet_runtime::testing::golden_broadcast_relu,
      output_data, kAnetRuntimeActRelu);
}

TEST(MulTest, BroadcastInt8NoActivationShouldMatchGolden) {
  int8_t input1_quantized[anet_runtime::testing::flat_size_broadcast];
  int8_t input2_quantized[anet_runtime::testing::flat_size_broadcast];
  int8_t golden_quantized[anet_runtime::testing::flat_size_broadcast];
  int8_t output_data[anet_runtime::testing::flat_size_broadcast];

  anet_runtime::testing::TestMulQuantized(
      anet_runtime::testing::dims_broadcast, anet_runtime::testing::input1_broadcast,
      input1_quantized, anet_runtime::testing::dims_scalar_broadcast,
      anet_runtime::testing::input2_broadcast, input2_quantized,
      anet_runtime::testing::input_scale_broadcast, 0,
      anet_runtime::testing::dims_broadcast, anet_runtime::testing::golden_broadcast,
      golden_quantized, anet_runtime::testing::output_scale_broadcast, 0, output_data,
      kAnetRuntimeActNone);
}

TEST(MulTest, BroadcastInt16NoActivationShouldMatchGolden) {
  int16_t input1_quantized[anet_runtime::testing::flat_size_broadcast];
  int16_t input2_quantized[anet_runtime::testing::flat_size_broadcast];
  int16_t golden_quantized[anet_runtime::testing::flat_size_broadcast];
  int16_t output_data[anet_runtime::testing::flat_size_broadcast];

  anet_runtime::testing::TestMulQuantized(
      anet_runtime::testing::dims_broadcast, anet_runtime::testing::input1_broadcast,
      input1_quantized, anet_runtime::testing::dims_scalar_broadcast,
      anet_runtime::testing::input2_broadcast, input2_quantized,
      anet_runtime::testing::input_scale_broadcast, 0,
      anet_runtime::testing::dims_broadcast, anet_runtime::testing::golden_broadcast,
      golden_quantized, anet_runtime::testing::output_scale_broadcast, 0, output_data,
      kAnetRuntimeActNone);
}

TEST(MulTest, SimpleInt32NoActivationShouldMatchGolden) {
  int32_t input1_quantized[anet_runtime::testing::flat_size_simple];
  int32_t input2_quantized[anet_runtime::testing::flat_size_simple];
  int32_t golden_quantized[anet_runtime::testing::flat_size_simple];
  int32_t output_data[anet_runtime::testing::flat_size_simple];

  // Int32 mul ignores quantization parameters with Antinet runtime and ANET_MICRO_RUNTIME. Use
  // TestMulQuantized method to convert float arrays to int32 arrays, but use
  // quantization parameters of 0.01 for both inputs and 0.0001 for output,
  // since input scales are multiplied together to get output scale when there
  // is no rescaling inside the op.
  anet_runtime::testing::TestMulQuantized(
      anet_runtime::testing::dims_simple, anet_runtime::testing::input1_simple,
      input1_quantized, anet_runtime::testing::dims_simple,
      anet_runtime::testing::input2_simple, input2_quantized, 0.01, 0,
      anet_runtime::testing::dims_simple, anet_runtime::testing::golden_simple,
      golden_quantized, 0.0001, 0, output_data, kAnetRuntimeActNone);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
