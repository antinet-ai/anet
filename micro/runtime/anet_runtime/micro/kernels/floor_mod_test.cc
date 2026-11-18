#include <type_traits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

void ExecuteFloorModTest(AnetRuntimeTensor* tensors, int tensors_count) {
  int kInputArrayData[] = {2, 0, 1};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(kInputArrayData);
  int kOutputArrayData[] = {1, 2};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(kOutputArrayData);

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_FLOOR_MOD();
  micro::KernelRunner runner(registration, tensors, tensors_count, inputs_array,
                             outputs_array, nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
}

template <typename T>
void TestFloorMod(int* input1_dims_data, const T* input1_data,
                  int* input2_dims_data, const T* input2_data,
                  int* expected_dims, const T* expected_data, T* output_data) {
  AnetRuntimeIntArray* input1_dims = IntArrayFromInts(input1_dims_data);
  AnetRuntimeIntArray* input2_dims = IntArrayFromInts(input2_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(expected_dims);
  const int output_count = ElementCount(*output_dims);

  AnetRuntimeTensor tensors[] = {
      CreateTensor(input1_data, input1_dims),
      CreateTensor(input2_data, input2_dims),
      CreateTensor(output_data, output_dims),
  };
  constexpr int tensors_count = std::extent<decltype(tensors)>::value;

  ExecuteFloorModTest(tensors, tensors_count);

  for (int i = 0; i < output_count; i++) {
    EXPECT_EQ(expected_data[i], output_data[i]);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(FloorModTest, FloorModFloatSimple) {
  int kDims[] = {4, 1, 2, 2, 1};
  constexpr float kInput1[] = {10, 9, 11, 3};
  constexpr float kInput2[] = {2, 2, 3, 4};
  constexpr float kExpect[] = {0, 1, 2, 3};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];

  anet_runtime::testing::TestFloorMod(kDims, kInput1, kDims, kInput2, kDims, kExpect,
                                output_data);
}

TEST(FloorModTest, FloorModFloatNegativeValue) {
  int kDims[] = {4, 1, 2, 2, 1};
  constexpr float kInput1[] = {10, -9, -11, 7};
  constexpr float kInput2[] = {2, 2, -3, -4};
  constexpr float kExpect[] = {0, 1, -2, -1};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];

  anet_runtime::testing::TestFloorMod(kDims, kInput1, kDims, kInput2, kDims, kExpect,
                                output_data);
}

TEST(FloorModTest, FloorModFloatBroadcast) {
  int kDims1[] = {4, 1, 2, 2, 1};
  int kDims2[] = {1, 1};
  constexpr float kInput1[] = {10, -9, -11, 7};
  constexpr float kInput2[] = {-3};
  constexpr float kExpect[] = {-2, 0, -2, -2};
  constexpr int kOutputCount = std::extent<decltype(kExpect)>::value;
  float output_data[kOutputCount];

  anet_runtime::testing::TestFloorMod(kDims1, kInput1, kDims2, kInput2, kDims1,
                                kExpect, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
