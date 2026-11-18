#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/debug_log.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {

void TestUnpackThreeOutputsFloat(
    int* input_dims_data, const float* input_data, int axis,
    int* output1_dims_data, const float* expected_output1_data,
    int* output2_dims_data, const float* expected_output2_data,
    int* output3_dims_data, const float* expected_output3_data,
    float* output1_data, float* output2_data, float* output3_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output1_dims = IntArrayFromInts(output1_dims_data);
  AnetRuntimeIntArray* output2_dims = IntArrayFromInts(output2_dims_data);
  AnetRuntimeIntArray* output3_dims = IntArrayFromInts(output3_dims_data);
  const int output1_dims_count = ElementCount(*output1_dims);
  const int output2_dims_count = ElementCount(*output2_dims);
  const int output3_dims_count = ElementCount(*output3_dims);

  constexpr int input_size = 1;
  constexpr int output_size = 3;
  constexpr int tensors_size = input_size + output_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input_data, input_dims),
      CreateTensor(output1_data, output1_dims),
      CreateTensor(output2_data, output2_dims),
      CreateTensor(output3_data, output3_dims)};

  // Place a unique value in the uninitialized output buffer.
  for (int i = 0; i < output1_dims_count; ++i) {
    output1_data[i] = 23;
  }

  for (int i = 0; i < output2_dims_count; ++i) {
    output2_data[i] = 23;
  }

  for (int i = 0; i < output3_dims_count; ++i) {
    output3_data[i] = 23;
  }

  AnetRuntimeUnpackParams builtin_data = {
      3,
      axis,
  };

  int inputs_array_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {3, 1, 2, 3};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_UNPACK();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             reinterpret_cast<void*>(&builtin_data));

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output1_dims_count; ++i) {
    EXPECT_NEAR(expected_output1_data[i], output1_data[i], 1e-5f);
  }

  for (int i = 0; i < output2_dims_count; ++i) {
    EXPECT_NEAR(expected_output2_data[i], output2_data[i], 1e-5f);
  }

  for (int i = 0; i < output3_dims_count; ++i) {
    EXPECT_NEAR(expected_output3_data[i], output3_data[i], 1e-5f);
  }
}

void TestUnpackOneOutputFloat(int* input_dims_data, const float* input_data,
                              int axis, int* output_dims_data,
                              const float* expected_output_data,
                              float* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  constexpr int input_size = 1;
  constexpr int output_size = 1;
  constexpr int tensors_size = input_size + output_size;
  AnetRuntimeTensor tensors[tensors_size] = {CreateTensor(input_data, input_dims),
                                        CreateTensor(output_data, output_dims)};

  // Place a unique value in the uninitialized output buffer.
  for (int i = 0; i < output_dims_count; ++i) {
    output_data[i] = 23;
  }

  AnetRuntimeUnpackParams builtin_data = {
      1,
      axis,
  };

  int inputs_array_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 1};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_UNPACK();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             reinterpret_cast<void*>(&builtin_data));

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_dims_count; ++i) {
    EXPECT_NEAR(expected_output_data[i], output_data[i], 1e-5f);
  }
}

template <typename T>
void TestUnpackThreeOutputs(int* input_dims_data, const T* input_data, int axis,
                            int* output1_dims_data,
                            const T* expected_output1_data,
                            int* output2_dims_data,
                            const T* expected_output2_data,
                            int* output3_dims_data,
                            const T* expected_output3_data, T* output1_data,
                            T* output2_data, T* output3_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* output1_dims = IntArrayFromInts(output1_dims_data);
  AnetRuntimeIntArray* output2_dims = IntArrayFromInts(output2_dims_data);
  AnetRuntimeIntArray* output3_dims = IntArrayFromInts(output3_dims_data);
  const int output1_dims_count = ElementCount(*output1_dims);
  const int output2_dims_count = ElementCount(*output2_dims);
  const int output3_dims_count = ElementCount(*output3_dims);

  constexpr int input_size = 1;
  constexpr int output_size = 3;
  constexpr int tensors_size = input_size + output_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input_data, input_dims),
      CreateTensor(output1_data, output1_dims),
      CreateTensor(output2_data, output2_dims),
      CreateTensor(output3_data, output3_dims)};

  // Place a unique value in the uninitialized output buffer.
  for (int i = 0; i < output1_dims_count; ++i) {
    output1_data[i] = 23;
  }

  for (int i = 0; i < output2_dims_count; ++i) {
    output2_data[i] = 23;
  }

  for (int i = 0; i < output3_dims_count; ++i) {
    output3_data[i] = 23;
  }

  AnetRuntimeUnpackParams builtin_data = {
      3,
      axis,
  };

  int inputs_array_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {3, 1, 2, 3};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_UNPACK();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             reinterpret_cast<void*>(&builtin_data));

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output1_dims_count; ++i) {
    EXPECT_EQ(expected_output1_data[i], output1_data[i]);
  }

  for (int i = 0; i < output2_dims_count; ++i) {
    EXPECT_EQ(expected_output2_data[i], output2_data[i]);
  }

  for (int i = 0; i < output3_dims_count; ++i) {
    EXPECT_EQ(expected_output3_data[i], output3_data[i]);
  }
}

}  // namespace testing
}  // namespace anet_runtime

TEST(UnpackTest, UnpackFloatThreeOutputs) {
  int input_shape[] = {2, 3, 2};
  const float input_values[] = {1, 2, 3, 4, 5, 6};
  int output1_shape[] = {1, 2};
  const float output1_golden[] = {1, 2};
  int output2_shape[] = {1, 2};
  const float output2_golden[] = {3, 4};
  int output3_shape[] = {1, 2};
  const float output3_golden[] = {5, 6};
  constexpr int output1_dims_count = 2;
  constexpr int output2_dims_count = 2;
  constexpr int output3_dims_count = 2;
  float output1_data[output1_dims_count];
  float output2_data[output2_dims_count];
  float output3_data[output3_dims_count];
  anet_runtime::testing::TestUnpackThreeOutputsFloat(
      input_shape, input_values, 0, output1_shape, output1_golden,
      output2_shape, output2_golden, output3_shape, output3_golden,
      output1_data, output2_data, output3_data);
}

TEST(UnpackTest, UnpackFloatThreeOutputsNegativeAxisTwo) {
  int input_shape[] = {2, 3, 2};
  const float input_values[] = {1, 2, 3, 4, 5, 6};
  int output1_shape[] = {1, 2};
  const float output1_golden[] = {1, 2};
  int output2_shape[] = {1, 2};
  const float output2_golden[] = {3, 4};
  int output3_shape[] = {1, 2};
  const float output3_golden[] = {5, 6};
  constexpr int output1_dims_count = 2;
  constexpr int output2_dims_count = 2;
  constexpr int output3_dims_count = 2;
  float output1_data[output1_dims_count];
  float output2_data[output2_dims_count];
  float output3_data[output3_dims_count];
  anet_runtime::testing::TestUnpackThreeOutputsFloat(
      input_shape, input_values, -2, output1_shape, output1_golden,
      output2_shape, output2_golden, output3_shape, output3_golden,
      output1_data, output2_data, output3_data);
}

TEST(UnpackTest, UnpackFloatOneOutput) {
  int input_shape[] = {2, 1, 6};
  const float input_values[] = {1, 2, 3, 4, 5, 6};
  int output_shape[] = {1, 6};
  const float golden[] = {1, 2, 3, 4, 5, 6};
  constexpr int output_dims_count = 6;
  float output_data[output_dims_count];
  anet_runtime::testing::TestUnpackOneOutputFloat(input_shape, input_values, 0,
                                            output_shape, golden, output_data);
}

TEST(UnpackTest, UnpackInt16ThreeOutputs) {
  int input_shape[] = {2, 3, 2};
  const int16_t input_values[] = {1, 2, 3, 4, 5, 6};
  int output1_shape[] = {1, 2};
  const int16_t output1_golden[] = {1, 2};
  int output2_shape[] = {1, 2};
  const int16_t output2_golden[] = {3, 4};
  int output3_shape[] = {1, 2};
  const int16_t output3_golden[] = {5, 6};
  constexpr int output1_dims_count = 2;
  constexpr int output2_dims_count = 2;
  constexpr int output3_dims_count = 2;
  int16_t output1_data[output1_dims_count];
  int16_t output2_data[output2_dims_count];
  int16_t output3_data[output3_dims_count];
  anet_runtime::testing::TestUnpackThreeOutputs<int16_t>(
      input_shape, input_values, 0, output1_shape, output1_golden,
      output2_shape, output2_golden, output3_shape, output3_golden,
      output1_data, output2_data, output3_data);
}

TEST(UnpackTest, UnpackInt32ThreeOutputs) {
  int input_shape[] = {2, 3, 2};
  const int32_t input_values[] = {1, 2, 3, 4, 5, 6};
  int output1_shape[] = {1, 2};
  const int32_t output1_golden[] = {1, 2};
  int output2_shape[] = {1, 2};
  const int32_t output2_golden[] = {3, 4};
  int output3_shape[] = {1, 2};
  const int32_t output3_golden[] = {5, 6};
  constexpr int output1_dims_count = 2;
  constexpr int output2_dims_count = 2;
  constexpr int output3_dims_count = 2;
  int32_t output1_data[output1_dims_count];
  int32_t output2_data[output2_dims_count];
  int32_t output3_data[output3_dims_count];
  anet_runtime::testing::TestUnpackThreeOutputs<int32_t>(
      input_shape, input_values, 0, output1_shape, output1_golden,
      output2_shape, output2_golden, output3_shape, output3_golden,
      output1_data, output2_data, output3_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
