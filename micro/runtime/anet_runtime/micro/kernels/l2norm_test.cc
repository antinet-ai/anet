#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

// used to set the quantization parameters for the int8_t and tests
constexpr float kInputMin = -2.0;
constexpr float kInputMax = 2.0;
constexpr float kOutputMin = -1.0;
constexpr float kOutputMax = 127.0 / 128.0;

AnetRuntimeTensor CreateL2NormTensor(const float* data, AnetRuntimeIntArray* dims,
                                bool is_input) {
  return CreateTensor(data, dims);
}

template <typename T>
AnetRuntimeTensor CreateL2NormTensor(const T* data, AnetRuntimeIntArray* dims,
                                bool is_input) {
  float kInputScale = ScaleFromMinMax<T>(kInputMin, kInputMax);
  int kInputZeroPoint = ZeroPointFromMinMax<T>(kInputMin, kInputMax);
  float kOutputScale = ScaleFromMinMax<T>(kOutputMin, kOutputMax);
  int kOutputZeroPoint = ZeroPointFromMinMax<T>(kOutputMin, kOutputMax);
  AnetRuntimeTensor tensor;
  if (is_input) {
    tensor = CreateQuantizedTensor(data, dims, kInputScale, kInputZeroPoint);
  } else {
    tensor = CreateQuantizedTensor(data, dims, kOutputScale, kOutputZeroPoint);
  }

  tensor.quantization.type = kAnetRuntimeAffineQuantization;
  return tensor;
}

template <typename T>
void TestL2Normalization(int* input_dims_data, const T* input_data,
                         const T* expected_output_data, T* output_data) {
  AnetRuntimeIntArray* dims = IntArrayFromInts(input_dims_data);

  const int output_dims_count = ElementCount(*dims);

  constexpr int tensors_size = 2;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateL2NormTensor(input_data, dims, true),
      CreateL2NormTensor(output_data, dims, false),
  };

  int inputs_array_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 1};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  AnetRuntimeL2NormParams builtin_data = {kAnetRuntimeActNone};

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_L2_NORMALIZATION();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             reinterpret_cast<void*>(&builtin_data));

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_dims_count; ++i) {
    EXPECT_EQ(expected_output_data[i], output_data[i]);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(L2normTest, SimpleFloatTest) {
  int input_dims[] = {4, 1, 1, 1, 6};
  constexpr int data_length = 6;
  const float input_data[data_length] = {-1.1, 0.6, 0.7, 1.2, -0.7, 0.1};
  const float expected_output_data[data_length] = {-0.55, 0.3,   0.35,
                                                   0.6,   -0.35, 0.05};
  float output_data[data_length];

  anet_runtime::testing::TestL2Normalization<float>(
      input_dims, input_data, expected_output_data, output_data);
}

TEST(L2normTest, ZerosVectorFloatTest) {
  int input_dims[] = {4, 1, 1, 1, 6};
  constexpr int data_length = 6;
  const float input_data[data_length] = {0, 0, 0, 0, 0, 0};
  const float expected_output_data[data_length] = {0, 0, 0, 0, 0, 0};
  float output_data[data_length];

  anet_runtime::testing::TestL2Normalization<float>(
      input_dims, input_data, expected_output_data, output_data);
}

TEST(L2normTest, SimpleFloatWithRankLessThanFourTest) {
  int input_dims[] = {4, 1, 1, 1, 6};
  constexpr int data_length = 6;
  const float input_data[data_length] = {-1.1, 0.6, 0.7, 1.2, -0.7, 0.1};
  const float expected_output_data[data_length] = {-0.55, 0.3,   0.35,
                                                   0.6,   -0.35, 0.05};
  float output_data[data_length];

  anet_runtime::testing::TestL2Normalization<float>(
      input_dims, input_data, expected_output_data, output_data);
}

TEST(L2normTest, MultipleBatchFloatTest) {
  int input_dims[] = {4, 3, 1, 1, 6};
  constexpr int data_length = 18;
  const float input_data[data_length] = {
      -1.1, 0.6, 0.7, 1.2, -0.7, 0.1,  // batch 1
      -1.1, 0.6, 0.7, 1.2, -0.7, 0.1,  // batch 2
      -1.1, 0.6, 0.7, 1.2, -0.7, 0.1,  // batch 3
  };
  const float expected_output_data[data_length] = {
      -0.55, 0.3, 0.35, 0.6, -0.35, 0.05,  // batch 1
      -0.55, 0.3, 0.35, 0.6, -0.35, 0.05,  // batch 2
      -0.55, 0.3, 0.35, 0.6, -0.35, 0.05,  // batch 3
  };
  float output_data[data_length];

  anet_runtime::testing::TestL2Normalization<float>(
      input_dims, input_data, expected_output_data, output_data);
}

TEST(L2normTest, SimpleInt8Test) {
  int input_dims[] = {4, 1, 1, 1, 6};
  constexpr int data_length = 6;
  const int8_t input_data[data_length] = {-71, 37, 44, 76, -46, 5};
  const int8_t expected_output[data_length] = {-70, 38, 45, 77, -45, 6};
  int8_t output_data[data_length];

  anet_runtime::testing::TestL2Normalization<int8_t>(input_dims, input_data,
                                               expected_output, output_data);
}

TEST(L2normTest, ZerosVectorInt8Test) {
  int input_dims[] = {4, 1, 1, 1, 6};
  constexpr int data_length = 6;
  const int8_t input_data[data_length] = {-1, -1, -1, -1, -1, -1};
  const int8_t expected_output[data_length] = {0, 0, 0, 0, 0, 0};
  int8_t output_data[data_length];

  anet_runtime::testing::TestL2Normalization<int8_t>(input_dims, input_data,
                                               expected_output, output_data);
}

TEST(L2normTest, MultipleBatchInt8Test) {
  int input_dims[] = {2, 3, 6};
  constexpr int data_length = 18;
  const int8_t input_data[data_length] = {
      -71, 37, 44, 76, -46, 5,  // batch 1
      -71, 37, 44, 76, -46, 5,  // batch 2
      -71, 37, 44, 76, -46, 5,  // batch 3
  };
  const int8_t expected_output[data_length] = {
      -70, 38, 45, 77, -45, 6,  // batch 1
      -70, 38, 45, 77, -45, 6,  // batch 2
      -70, 38, 45, 77, -45, 6,  // batch 3
  };
  int8_t output_data[data_length];

  anet_runtime::testing::TestL2Normalization<int8_t>(input_dims, input_data,
                                               expected_output, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
