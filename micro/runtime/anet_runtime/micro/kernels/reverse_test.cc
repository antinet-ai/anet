#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

constexpr int kNumInputs = 2;
constexpr int kNumOutputs = 1;
constexpr int kInputTensorIndex_0 = 0;
constexpr int kInputTensorIndex_1 = 1;
constexpr int kOutputTensorIndex = 2;

void ExecuteReverseTest(AnetRuntimeTensor* tensors, int tensors_count) {
  int kInputArrayData[] = {kNumInputs, kInputTensorIndex_0,
                           kInputTensorIndex_1};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(kInputArrayData);
  int kOutputArrayData[] = {kNumOutputs, kOutputTensorIndex};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(kOutputArrayData);

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_REVERSE_V2();
  micro::KernelRunner runner(registration, tensors, tensors_count, inputs_array,
                             outputs_array, nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
}

template <typename T>
void TestReverse(int* input_dims_data[kNumInputs], const T* input_data_0,
                 const int32_t* input_data_1, int* expected_dims,
                 const T* expected_data, T* output_data) {
  AnetRuntimeIntArray* input_dims_0 = IntArrayFromInts(input_dims_data[0]);
  AnetRuntimeIntArray* input_dims_1 = IntArrayFromInts(input_dims_data[1]);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(expected_dims);
  const int output_count = ElementCount(*output_dims);

  AnetRuntimeTensor tensors[] = {
      CreateTensor(input_data_0, input_dims_0),
      CreateTensor(input_data_1, input_dims_1),
      CreateTensor(output_data, output_dims),
  };
  constexpr int tensors_count = std::extent<decltype(tensors)>::value;
  ExecuteReverseTest(tensors, tensors_count);

  // check output data against expected
  for (int i = 0; i < output_count; i++) {
    EXPECT_NEAR(expected_data[i], output_data[i], 0);
  }

  EXPECT_EQ(output_dims->size, tensors[kOutputTensorIndex].dims->size);
  for (int i = 0; i < output_dims->size; i++) {
    EXPECT_EQ(output_dims->data[i], tensors[kOutputTensorIndex].dims->data[i]);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

// float32 tests.
TEST(ReverseTest, ReverseOpTestFloatOneDimension) {
  int kInputDims_0[] = {1, 4};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {1, 4};

  const float kInput_0[] = {1, 2, 3, 4};
  const int32_t kInput_1[] = {0};
  const float kExpect[] = {4, 3, 2, 1};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestFloatMultiDimensions) {
  int kInputDims_0[] = {3, 4, 3, 2};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 4, 3, 2};

  const float kInput_0[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                            13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  const int32_t kInput_1[] = {1};
  const float kExpect[] = {5,  6,  3,  4,  1,  2,  11, 12, 9,  10, 7,  8,
                           17, 18, 15, 16, 13, 14, 23, 24, 21, 22, 19, 20};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

// int32 tests
TEST(ReverseTest, ReverseOpTestInt32OneDimension) {
  int kInputDims_0[] = {1, 4};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {1, 4};

  const int32_t kInput_0[] = {1, 2, 3, 4};
  const int32_t kInput_1[] = {0};
  const int32_t kExpect[] = {4, 3, 2, 1};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int32_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestInt32MultiDimensions) {
  int kInputDims_0[] = {3, 4, 3, 2};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 4, 3, 2};

  const int32_t kInput_0[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                              13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  const int32_t kInput_1[] = {1};
  const int32_t kExpect[] = {5,  6,  3,  4,  1,  2,  11, 12, 9,  10, 7,  8,
                             17, 18, 15, 16, 13, 14, 23, 24, 21, 22, 19, 20};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int32_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestInt32MultiDimensionsFirst) {
  int kInputDims_0[] = {3, 3, 3, 3};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 3, 3, 3};

  const int32_t kInput_0[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,
                              10, 11, 12, 13, 14, 15, 16, 17, 18,
                              19, 20, 21, 22, 23, 24, 25, 26, 27};
  const int32_t kInput_1[] = {0};
  const int32_t kExpect[] = {19, 20, 21, 22, 23, 24, 25, 26, 27,
                             10, 11, 12, 13, 14, 15, 16, 17, 18,
                             1,  2,  3,  4,  5,  6,  7,  8,  9};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int32_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestInt32MultiDimensionsSecond) {
  int kInputDims_0[] = {3, 3, 3, 3};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 3, 3, 3};

  const int32_t kInput_0[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,
                              10, 11, 12, 13, 14, 15, 16, 17, 18,
                              19, 20, 21, 22, 23, 24, 25, 26, 27};
  const int32_t kInput_1[] = {1};
  const int32_t kExpect[] = {7,  8,  9,  4,  5,  6,  1,  2,  3,
                             16, 17, 18, 13, 14, 15, 10, 11, 12,
                             25, 26, 27, 22, 23, 24, 19, 20, 21};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int32_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestInt32MultiDimensionsThird) {
  int kInputDims_0[] = {3, 3, 3, 3};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 3, 3, 3};

  const int32_t kInput_0[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,
                              10, 11, 12, 13, 14, 15, 16, 17, 18,
                              19, 20, 21, 22, 23, 24, 25, 26, 27};
  const int32_t kInput_1[] = {2};
  const int32_t kExpect[] = {3,  2,  1,  6,  5,  4,  9,  8,  7,
                             12, 11, 10, 15, 14, 13, 18, 17, 16,
                             21, 20, 19, 24, 23, 22, 27, 26, 25};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int32_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestInt32MultiDimensionsFirstSecond) {
  int kInputDims_0[] = {3, 3, 3, 3};
  int kInputDims_1[] = {1, 2};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 3, 3, 3};

  const int32_t kInput_0[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,
                              10, 11, 12, 13, 14, 15, 16, 17, 18,
                              19, 20, 21, 22, 23, 24, 25, 26, 27};
  const int32_t kInput_1[] = {0, 1};

  const int32_t kExpect[] = {25, 26, 27, 22, 23, 24, 19, 20, 21,
                             16, 17, 18, 13, 14, 15, 10, 11, 12,
                             7,  8,  9,  4,  5,  6,  1,  2,  3};

  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int32_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestInt32MultiDimensionsSecondThird) {
  int kInputDims_0[] = {3, 3, 3, 3};
  int kInputDims_1[] = {1, 2};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 3, 3, 3};

  const int32_t kInput_0[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,
                              10, 11, 12, 13, 14, 15, 16, 17, 18,
                              19, 20, 21, 22, 23, 24, 25, 26, 27};
  const int32_t kInput_1[] = {1, 2};

  const int32_t kExpect[] = {9,  8,  7,  6,  5,  4,  3,  2,  1,
                             18, 17, 16, 15, 14, 13, 12, 11, 10,
                             27, 26, 25, 24, 23, 22, 21, 20, 19};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int32_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestInt32MultiDimensionsSecondFirst) {
  int kInputDims_0[] = {3, 3, 3, 3};
  int kInputDims_1[] = {1, 2};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 3, 3, 3};

  const int32_t kInput_0[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,
                              10, 11, 12, 13, 14, 15, 16, 17, 18,
                              19, 20, 21, 22, 23, 24, 25, 26, 27};
  const int32_t kInput_1[] = {1, 0};

  const int32_t kExpect[] = {25, 26, 27, 22, 23, 24, 19, 20, 21,
                             16, 17, 18, 13, 14, 15, 10, 11, 12,
                             7,  8,  9,  4,  5,  6,  1,  2,  3};

  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int32_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestInt32MultiDimensionsAll) {
  int kInputDims_0[] = {3, 3, 3, 3};
  int kInputDims_1[] = {1, 3};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 3, 3, 3};

  const int32_t kInput_0[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,
                              10, 11, 12, 13, 14, 15, 16, 17, 18,
                              19, 20, 21, 22, 23, 24, 25, 26, 27};
  const int32_t kInput_1[] = {0, 1, 2};
  const int32_t kExpect[] = {27, 26, 25, 24, 23, 22, 21, 20, 19,
                             18, 17, 16, 15, 14, 13, 12, 11, 10,
                             9,  8,  7,  6,  5,  4,  3,  2,  1};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int32_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

// uint8 tests
TEST(ReverseTest, ReverseOpTestUint8OneDimension) {
  int kInputDims_0[] = {1, 4};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {1, 4};

  const uint8_t kInput_0[] = {1, 2, 3, 4};
  const int32_t kInput_1[] = {0};
  const uint8_t kExpect[] = {4, 3, 2, 1};

  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  uint8_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestUint8MultiDimensions) {
  int kInputDims_0[] = {3, 4, 3, 2};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 4, 3, 2};

  const uint8_t kInput_0[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                              13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  const int32_t kInput_1[] = {1};
  const uint8_t kExpect[] = {5,  6,  3,  4,  1,  2,  11, 12, 9,  10, 7,  8,
                             17, 18, 15, 16, 13, 14, 23, 24, 21, 22, 19, 20};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  uint8_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

// int8 tests
TEST(ReverseTest, ReverseOpTestInt8OneDimension) {
  int kInputDims_0[] = {1, 4};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {1, 4};

  const int8_t kInput_0[] = {1, 2, -1, -2};
  const int32_t kInput_1[] = {0};
  const int8_t kExpect[] = {-2, -1, 2, 1};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int8_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestInt8MultiDimensions) {
  int kInputDims_0[] = {3, 4, 3, 2};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 4, 3, 2};

  const int8_t kInput_0[] = {-1, -2, -3, -4, 5,   6,   7,   8,
                             9,  10, 11, 12, 13,  14,  15,  16,
                             17, 18, 19, 20, -21, -22, -23, -24};
  const int32_t kInput_1[] = {1};
  const int8_t kExpect[] = {5,  6,  -3, -4, -1, -2, 11,  12,  9,   10,  7,  8,
                            17, 18, 15, 16, 13, 14, -23, -24, -21, -22, 19, 20};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int8_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

// int16 tests
TEST(ReverseTest, ReverseOpTestInt16OneDimension) {
  int kInputDims_0[] = {1, 4};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {1, 4};

  const int16_t kInput_0[] = {1, 2, 3, 4};
  const int32_t kInput_1[] = {0};
  const int16_t kExpect[] = {4, 3, 2, 1};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int16_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestInt16MultiDimensions) {
  int kInputDims_0[] = {3, 4, 3, 2};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 4, 3, 2};

  const int16_t kInput_0[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                              13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  const int32_t kInput_1[] = {1};
  const int16_t kExpect[] = {5,  6,  3,  4,  1,  2,  11, 12, 9,  10, 7,  8,
                             17, 18, 15, 16, 13, 14, 23, 24, 21, 22, 19, 20};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int16_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

// int64 tests
TEST(ReverseTest, ReverseOpTestInt64OneDimension) {
  int kInputDims_0[] = {1, 4};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {1, 4};

  const int64_t kInput_0[] = {1, 2, 3, 4};
  const int32_t kInput_1[] = {0};
  const int64_t kExpect[] = {4, 3, 2, 1};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int64_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

TEST(ReverseTest, ReverseOpTestInt64MultiDimensions) {
  int kInputDims_0[] = {3, 4, 3, 2};
  int kInputDims_1[] = {1, 1};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1};
  int kOutputDims[] = {3, 4, 3, 2};

  const int64_t kInput_0[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                              13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  const int32_t kInput_1[] = {1};
  const int64_t kExpect[] = {5,  6,  3,  4,  1,  2,  11, 12, 9,  10, 7,  8,
                             17, 18, 15, 16, 13, 14, 23, 24, 21, 22, 19, 20};
  const int kOutputCount = std::extent<decltype(kExpect)>::value;
  int64_t output_data[kOutputCount];

  anet_runtime::testing::TestReverse(kInputDims, kInput_0, kInput_1, kOutputDims,
                               kExpect, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
