#include <type_traits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

constexpr int kMaxInputTensors = 3;
constexpr int kMaxOutputTensors = 1;

void ExecuteAddN(AnetRuntimeTensor* tensors, int tensors_count) {
  int input_array_data[kMaxInputTensors + kMaxOutputTensors] = {tensors_count -
                                                                1};
  for (int i = 1; i < tensors_count; i++) {
    input_array_data[i] = i - 1;
  }
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(input_array_data);
  int kOutputArrayData[] = {1, tensors_count - 1};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(kOutputArrayData);

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_ADD_N();
  micro::KernelRunner runner(registration, tensors, tensors_count, inputs_array,
                             outputs_array, nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
}

template <typename T>
void TestAddN(int* input_dims_data, const T* const* input_data,
              int input_data_count, int* expected_dims, const T* expected_data,
              T* output_data) {
  EXPECT_LE(input_data_count, kMaxInputTensors);

  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(expected_dims);
  const int output_count = ElementCount(*output_dims);

  AnetRuntimeTensor tensors[kMaxInputTensors + kMaxOutputTensors] = {};
  for (int i = 0; i < input_data_count; i++) {
    tensors[i] = CreateTensor(input_data[i], input_dims);
  }
  tensors[input_data_count] = CreateTensor(output_data, output_dims);

  ExecuteAddN(tensors, input_data_count + 1);

  for (int i = 0; i < output_count; i++) {
    EXPECT_EQ(expected_data[i], output_data[i]);
  }
}

// min/max are used to compute scale, zero-point, compare tolerance
template <typename T, int kNumInputs, int kOutputSize>
struct TestQuantParams {
  float data_min;                         // input and output data minimum value
  float data_max;                         // input and output data maximum value
  T input_data[kNumInputs][kOutputSize];  // quantized input storage
  T output_data[kOutputSize];             // quantized output storage
};

// for quantized Add, the error shouldn't exceed step
template <typename T>
float GetTolerance(float min, float max) {
  float kQuantizedStep =
      2.0f * (max - min) /
      (std::numeric_limits<T>::max() - std::numeric_limits<T>::min());
  return kQuantizedStep;
}

template <typename T, int kNumInputs, int kOutputSize>
void TestAddNQuantized(TestQuantParams<T, kNumInputs, kOutputSize>* params,
                       int* input_dims_data, const float* const* input_data,
                       int* expected_dims, const float* expected_data,
                       float* output_data) {
  EXPECT_LE(kNumInputs, kMaxInputTensors);

  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(expected_dims);

  const float scale = ScaleFromMinMax<T>(params->data_min, params->data_max);
  const int zero_point =
      ZeroPointFromMinMax<T>(params->data_min, params->data_max);

  AnetRuntimeTensor tensors[kMaxInputTensors + kMaxOutputTensors] = {};
  for (int i = 0; i < kNumInputs; i++) {
    tensors[i] = CreateQuantizedTensor(input_data[i], params->input_data[i],
                                       input_dims, scale, zero_point);
  }
  tensors[kNumInputs] = CreateQuantizedTensor(params->output_data, output_dims,
                                              scale, zero_point);

  ExecuteAddN(tensors, kNumInputs + 1);

  Dequantize(params->output_data, kOutputSize, scale, zero_point, output_data);
  const float kTolerance = GetTolerance<T>(params->data_min, params->data_max);
  for (int i = 0; i < kOutputSize; i++) {
    EXPECT_NEAR(expected_data[i], output_data[i], kTolerance);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(AddNTest, FloatAddNOpAddMultipleTensors) {
  int kDims[] = {4, 1, 2, 2, 1};
  constexpr float kInput1[] = {-2.0, 0.2, 0.7, 0.8};
  constexpr float kInput2[] = {0.1, 0.2, 0.3, 0.5};
  constexpr float kInput3[] = {0.5, 0.1, 0.1, 0.2};
  constexpr float kExpect[] = {-1.4, 0.5, 1.1, 1.5};
  const float* kInputs[anet_runtime::testing::kMaxInputTensors] = {
      kInput1,
      kInput2,
      kInput3,
  };
  constexpr int kInputCount = std::extent<decltype(kInputs)>::value;
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];

  anet_runtime::testing::TestAddN(kDims, kInputs, kInputCount, kDims, kExpect,
                            output_data);
}

TEST(AddNTest, Int8AddNOpAddMultipleTensors) {
  int kDims[] = {4, 1, 2, 2, 1};
  constexpr float kInput1[] = {-2.0, 0.2, 0.7, 0.8};
  constexpr float kInput2[] = {0.1, 0.2, 0.3, 0.5};
  constexpr float kInput3[] = {0.5, 0.1, 0.1, 0.2};
  constexpr float kExpect[] = {-1.4, 0.5, 1.1, 1.5};
  const float* kInputs[anet_runtime::testing::kMaxInputTensors] = {
      kInput1,
      kInput2,
      kInput3,
  };
  constexpr int kInputCount = std::extent<decltype(kInputs)>::value;
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];

  anet_runtime::testing::TestQuantParams<int8_t, kInputCount, kOutputCount> params =
      {};
  params.data_min = -3.0;
  params.data_max = 3.0;

  anet_runtime::testing::TestAddNQuantized<int8_t, kInputCount, kOutputCount>(
      &params, kDims, kInputs, kDims, kExpect, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
