#include <type_traits>

#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {

typedef struct {
  EmptyStructPlaceholder placeholder;
} AnetRuntimeSelectParams;

template <typename T>
void TestSelect(int* input1_dims_data, const bool* input1_data,
                int* input2_dims_data, const T* input2_data,
                int* input3_dims_data, const T* input3_data,
                int* output_dims_data, T* output_data) {
  AnetRuntimeIntArray* input1_dims = IntArrayFromInts(input1_dims_data);
  AnetRuntimeIntArray* input2_dims = IntArrayFromInts(input2_dims_data);
  AnetRuntimeIntArray* input3_dims = IntArrayFromInts(input3_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  constexpr int input_size = 3;
  constexpr int output_size = 1;
  constexpr int tensors_size = input_size + output_size;
  AnetRuntimeTensor tensors[tensors_size] = {CreateTensor(input1_data, input1_dims),
                                        CreateTensor(input2_data, input2_dims),
                                        CreateTensor(input3_data, input3_dims),
                                        CreateTensor(output_data, output_dims)};

  int inputs_array_data[] = {3, 0, 1, 2};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 3};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  AnetRuntimeSelectParams builtin_data;
  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_SELECT_V2();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             reinterpret_cast<void*>(&builtin_data));

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
}

template <typename T>
void ExpectEqual(int* dims, const T* expected_data, const T* output_data) {
  AnetRuntimeIntArray* dims_array = IntArrayFromInts(dims);
  const int element_count = ElementCount(*dims_array);
  for (int i = 0; i < element_count; ++i) {
    EXPECT_EQ(expected_data[i], output_data[i]);
  }
}

template <typename T>
void ExpectNear(int* dims, const T* expected_data, const T* output_data) {
  AnetRuntimeIntArray* dims_array = IntArrayFromInts(dims);
  const int element_count = ElementCount(*dims_array);
  for (int i = 0; i < element_count; ++i) {
    EXPECT_NEAR(expected_data[i], output_data[i], 1e-5f);
  }
}

}  // namespace testing
}  // namespace anet_runtime

TEST(SelectTest, SelectFloat) {
  int inout_shape[] = {4, 1, 1, 1, 4};

  const bool input1_data[] = {true, false, true, false};
  const float input2_data[] = {0.1f, 0.2f, 0.3f, 0.4f};
  const float input3_data[] = {0.5f, 0.6f, 0.7f, 0.8f};
  const float expected_output[] = {0.1f, 0.6f, 0.3, 0.8f};

  float output_data[4];
  anet_runtime::testing::TestSelect(inout_shape, input1_data, inout_shape,
                              input2_data, inout_shape, input3_data,
                              inout_shape, output_data);
  anet_runtime::testing::ExpectNear(inout_shape, expected_output, output_data);
}

TEST(SelectTest, SelectInt8) {
  int inout_shape[] = {4, 1, 1, 1, 4};

  const bool input1_data[] = {false, true, false, false};
  const int8_t input2_data[] = {1, -2, 3, 4};
  const int8_t input3_data[] = {5, 6, 7, -8};
  const int8_t expected_output[] = {5, -2, 7, -8};

  int8_t output_data[4];
  anet_runtime::testing::TestSelect(inout_shape, input1_data, inout_shape,
                              input2_data, inout_shape, input3_data,
                              inout_shape, output_data);
  anet_runtime::testing::ExpectEqual(inout_shape, expected_output, output_data);
}

TEST(SelectTest, SelectInt16) {
  int inout_shape[] = {4, 1, 1, 1, 4};

  const bool input1_data[] = {false, true, false, false};
  const int16_t input2_data[] = {1, 2, 3, 4};
  const int16_t input3_data[] = {5, 6, 7, 8};
  const int16_t expected_output[] = {5, 2, 7, 8};

  int16_t output_data[4];
  anet_runtime::testing::TestSelect(inout_shape, input1_data, inout_shape,
                              input2_data, inout_shape, input3_data,
                              inout_shape, output_data);
  anet_runtime::testing::ExpectEqual(inout_shape, expected_output, output_data);
}

TEST(SelectTest, BroadcastSelectInt16OneDimensionConditionWithSingleValue) {
  int input1_shape[] = {1, 1};
  int input2_shape[] = {5, 1, 2, 2, 2, 1};
  int input3_shape[] = {4, 1, 2, 2, 1};

  const bool input1_data[] = {false};
  const int16_t input2_data[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int16_t input3_data[] = {9, 10, 11, 12};
  const int16_t expected_output[] = {9, 10, 11, 12, 9, 10, 11, 12};

  int16_t output_data[8];
  anet_runtime::testing::TestSelect(input1_shape, input1_data, input2_shape,
                              input2_data, input3_shape, input3_data,
                              input2_shape, output_data);
  anet_runtime::testing::ExpectEqual(input2_shape, expected_output, output_data);
}

TEST(SelectTest, BroadcastSelectInt16LesserThan4D) {
  int input1_shape[] = {2, 1, 2};
  int inout_shape[] = {3, 1, 2, 2};

  const bool input1_data[] = {false, true};
  const int16_t input2_data[] = {1, 2, 3, 4};
  const int16_t input3_data[] = {5, 6, 7, 8};
  const int16_t expected_output[] = {5, 2, 7, 4};

  int16_t output_data[4];
  anet_runtime::testing::TestSelect(input1_shape, input1_data, inout_shape,
                              input2_data, inout_shape, input3_data,
                              inout_shape, output_data);
  anet_runtime::testing::ExpectEqual(inout_shape, expected_output, output_data);
}

TEST(SelectTest, BroadcastSelectInt16OnFalseValue) {
  int input1_shape[] = {1, 1};
  int inout_shape[] = {3, 1, 2, 2};

  const bool input1_data[] = {false};
  const int16_t input2_data[] = {1, 2, 3, 4};
  const int16_t input3_data[] = {5, 6, 7, 8};
  const int16_t expected_output[] = {5, 6, 7, 8};

  int16_t output_data[4];
  anet_runtime::testing::TestSelect(input1_shape, input1_data, inout_shape,
                              input2_data, inout_shape, input3_data,
                              inout_shape, output_data);
  anet_runtime::testing::ExpectEqual(inout_shape, expected_output, output_data);
}

TEST(SelectTest, BroadcastSelectInt16) {
  int input1_shape[] = {2, 1, 2};
  int inout_shape[] = {3, 1, 2, 2};

  const bool input1_data[] = {false, true};
  const int16_t input2_data[] = {1, 2, 3, 4};
  const int16_t input3_data[] = {5, 6, 7, 7};
  const int16_t expected_output[] = {5, 2, 7, 4};

  int16_t output_data[4];
  anet_runtime::testing::TestSelect(input1_shape, input1_data, inout_shape,
                              input2_data, inout_shape, input3_data,
                              inout_shape, output_data);
  anet_runtime::testing::ExpectEqual(inout_shape, expected_output, output_data);
}

TEST(SelectTest, BroadcastSelectInt16OneDimensionConditionWithTwoValues) {
  int input1_shape[] = {1, 2};
  int input_shape[] = {4, 2, 1, 2, 1};
  int output_shape[] = {4, 2, 1, 2, 2};

  const bool input1_data[] = {false, true};
  const int16_t input2_data[] = {1, 2, 3, 4};
  const int16_t input3_data[] = {5, 6, 7, 8};
  const int16_t expected_output[] = {5, 1, 6, 2, 7, 3, 8, 4};

  int16_t output_data[8];
  anet_runtime::testing::TestSelect(input1_shape, input1_data, input_shape,
                              input2_data, input_shape, input3_data,
                              output_shape, output_data);
  anet_runtime::testing::ExpectEqual(output_shape, expected_output, output_data);
}

TEST(SelectTest, MixedFlatSizeOneInputsWithScalarInputConditionTensor) {
  int input1_shape[] = {0};  // conditional data is a scalar
  int input_shape[] = {1, 1};
  int output_shape[] = {0};  // output data is a scalar

  const bool input1_data[] = {false};
  const int16_t input2_data[] = {1};
  const int16_t input3_data[] = {5};
  const int16_t expected_output[] = {5};

  int16_t output_data[std::extent<decltype(expected_output)>::value];
  anet_runtime::testing::TestSelect(input1_shape, input1_data, input_shape,
                              input2_data, input_shape, input3_data,
                              output_shape, output_data);
  anet_runtime::testing::ExpectEqual(output_shape, expected_output, output_data);
}

TEST(SelectTest, MixedFlatSizeOneInputsWithScalarInputXTensor) {
  int input2_shape[] = {0};  // x data is a scalar
  int input_shape[] = {1, 1};
  int output_shape[] = {0};  // output data is a scalar

  const bool input1_data[] = {true};
  const int16_t input2_data[] = {1};
  const int16_t input3_data[] = {5};
  const int16_t expected_output[] = {1};

  int16_t output_data[std::extent<decltype(expected_output)>::value];
  anet_runtime::testing::TestSelect(input_shape, input1_data, input2_shape,
                              input2_data, input_shape, input3_data,
                              output_shape, output_data);
  anet_runtime::testing::ExpectEqual(output_shape, expected_output, output_data);
}

TEST(SelectTest, MixedFlatSizeOneInputsWithScalarInputYTensor) {
  int input3_shape[] = {0};  // y data is a scalar
  int input_shape[] = {1, 1};
  int output_shape[] = {0};  // output data is a scalar

  const bool input1_data[] = {false};
  const int16_t input2_data[] = {1};
  const int16_t input3_data[] = {5};
  const int16_t expected_output[] = {5};

  int16_t output_data[std::extent<decltype(expected_output)>::value];
  anet_runtime::testing::TestSelect(input_shape, input1_data, input_shape,
                              input2_data, input3_shape, input3_data,
                              output_shape, output_data);
  anet_runtime::testing::ExpectEqual(output_shape, expected_output, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
