#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

constexpr int kNumInputs = 3;
constexpr int kNumOutputs = 1;
constexpr int kInputTensorIndex_0 = 0;
constexpr int kInputTensorIndex_1 = 1;
constexpr int kInputTensorIndex_2 = 2;
constexpr int kOutputTensorIndex = 3;

void ExecuteDynamicUpdateSliceTest(AnetRuntimeTensor* tensors, int tensors_count) {
  int kInputArrayData[] = {kNumInputs, kInputTensorIndex_0, kInputTensorIndex_1,
                           kInputTensorIndex_2};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(kInputArrayData);
  int kOutputArrayData[] = {kNumOutputs, kOutputTensorIndex};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(kOutputArrayData);

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_DYNAMIC_UPDATE_SLICE();
  micro::KernelRunner runner(registration, tensors, tensors_count, inputs_array,
                             outputs_array, nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
}

template <typename T, typename U>
void TestDynamicUpdateSlice(int* input_dims_data[kNumInputs],
                            const T* input_data_0, const T* input_data_1,
                            const U* input_data_2, const T* golden_data,
                            int* expected_dims, T* output_data) {
  AnetRuntimeIntArray* input_dims_0 = IntArrayFromInts(input_dims_data[0]);
  AnetRuntimeIntArray* input_dims_1 = IntArrayFromInts(input_dims_data[1]);
  AnetRuntimeIntArray* input_dims_2 = IntArrayFromInts(input_dims_data[2]);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(expected_dims);
  const int output_count = ElementCount(*output_dims);

  AnetRuntimeTensor tensors[] = {
      CreateTensor(input_data_0, input_dims_0),
      CreateTensor(input_data_1, input_dims_1),
      CreateTensor(input_data_2, input_dims_2),
      CreateTensor(output_data, output_dims),
  };
  constexpr int tensors_count = std::extent<decltype(tensors)>::value;
  ExecuteDynamicUpdateSliceTest(tensors, tensors_count);

  // check output data against expected
  for (int i = 0; i < output_count; i++) {
    EXPECT_EQ(golden_data[i], output_data[i]);
  }

  // check output dimensions (relocated) against original dimensions
  EXPECT_EQ(output_dims->size, tensors[kOutputTensorIndex].dims->size);
  for (int i = 0; i < output_dims->size; i++) {
    EXPECT_EQ(output_dims->data[i], tensors[kOutputTensorIndex].dims->data[i]);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(DynamicUpdateSliceTest, DynamicUpdateSliceOpTestSimpleFloat) {
  int kInputDims_0[] = {2, 3, 3};
  int kInputDims_1[] = {2, 2, 1};
  int kInputDims_2[] = {1, 2};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1,
                                                  kInputDims_2};
  int kOutputDims[] = {2, 3, 3};

  constexpr float kInput_0[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  constexpr float kInput_1[] = {-1, -2};
  constexpr int32_t kInput_2[] = {1, 1};
  constexpr float kExpect[] = {1, 2, 3, 4, -1, 6, 7, -2, 9};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];

  anet_runtime::testing::TestDynamicUpdateSlice<float, int32_t>(
      kInputDims, kInput_0, kInput_1, kInput_2, kExpect, kOutputDims,
      output_data);
}

TEST(DynamicUpdateSliceTest, DynamicUpdateSliceOpTestSimpleInt8) {
  int kInputDims_0[] = {2, 3, 3};
  int kInputDims_1[] = {2, 2, 1};
  int kInputDims_2[] = {1, 2};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1,
                                                  kInputDims_2};
  int kOutputDims[] = {2, 3, 3};

  constexpr int8_t kInput_0[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  constexpr int8_t kInput_1[] = {-1, -2};
  constexpr int32_t kInput_2[] = {1, 1};
  constexpr int8_t kExpect[] = {1, 2, 3, 4, -1, 6, 7, -2, 9};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  int8_t output_data[kOutputCount];

  anet_runtime::testing::TestDynamicUpdateSlice<int8_t, int32_t>(
      kInputDims, kInput_0, kInput_1, kInput_2, kExpect, kOutputDims,
      output_data);
}

TEST(DynamicUpdateSliceTest, DynamicUpdateSliceOpTestSimpleInt16) {
  int kInputDims_0[] = {2, 3, 3};
  int kInputDims_1[] = {2, 2, 1};
  int kInputDims_2[] = {1, 2};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1,
                                                  kInputDims_2};
  int kOutputDims[] = {2, 3, 3};

  constexpr int16_t kInput_0[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  constexpr int16_t kInput_1[] = {-1, -2};
  constexpr int32_t kInput_2[] = {1, 1};
  constexpr int16_t kExpect[] = {1, 2, 3, 4, -1, 6, 7, -2, 9};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  int16_t output_data[kOutputCount];

  anet_runtime::testing::TestDynamicUpdateSlice<int16_t, int32_t>(
      kInputDims, kInput_0, kInput_1, kInput_2, kExpect, kOutputDims,
      output_data);
}

TEST(DynamicUpdateSliceTest, DynamicUpdateSliceOpTestSimpleInt32) {
  int kInputDims_0[] = {2, 3, 3};
  int kInputDims_1[] = {2, 2, 1};
  int kInputDims_2[] = {1, 2};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1,
                                                  kInputDims_2};
  int kOutputDims[] = {2, 3, 3};

  constexpr int32_t kInput_0[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  constexpr int32_t kInput_1[] = {-1, -2};
  constexpr int32_t kInput_2[] = {1, 1};
  constexpr int32_t kExpect[] = {1, 2, 3, 4, -1, 6, 7, -2, 9};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  int32_t output_data[kOutputCount];

  anet_runtime::testing::TestDynamicUpdateSlice<int32_t, int32_t>(
      kInputDims, kInput_0, kInput_1, kInput_2, kExpect, kOutputDims,
      output_data);
}

TEST(DynamicUpdateSliceTest, DynamicUpdateSliceOpTestSimpleInt8IndicesI64) {
  int kInputDims_0[] = {2, 3, 3};
  int kInputDims_1[] = {2, 2, 1};
  int kInputDims_2[] = {1, 2};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1,
                                                  kInputDims_2};
  int kOutputDims[] = {2, 3, 3};

  constexpr int8_t kInput_0[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  constexpr int8_t kInput_1[] = {-1, -2};
  constexpr int64_t kInput_2[] = {1, 1};
  constexpr int8_t kExpect[] = {1, 2, 3, 4, -1, 6, 7, -2, 9};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  int8_t output_data[kOutputCount];

  anet_runtime::testing::TestDynamicUpdateSlice<int8_t, int64_t>(
      kInputDims, kInput_0, kInput_1, kInput_2, kExpect, kOutputDims,
      output_data);
}

TEST(DynamicUpdateSliceTest, DynamicUpdateSliceOpTestBoundaryTest) {
  int kInputDims_0[] = {2, 3, 3};
  int kInputDims_1[] = {2, 2, 2};
  int kInputDims_2[] = {1, 2};
  int* kInputDims[anet_runtime::testing::kNumInputs] = {kInputDims_0, kInputDims_1,
                                                  kInputDims_2};
  int kOutputDims[] = {2, 3, 3};

  constexpr float kInput_0[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  constexpr float kInput_1[] = {-1, -2, -3, -4};
  constexpr int32_t kInput_2[] = {2, 2};
  constexpr float kExpect[] = {1, 2, 3, 4, -1, -2, 7, -3, -4};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];

  anet_runtime::testing::TestDynamicUpdateSlice<float, int32_t>(
      kInputDims, kInput_0, kInput_1, kInput_2, kExpect, kOutputDims,
      output_data);
}
ANET_RUNTIME_MICRO_TESTS_MAIN
