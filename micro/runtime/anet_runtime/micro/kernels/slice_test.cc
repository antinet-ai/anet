#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

template <typename dataT, typename shapeT>
void TestSlice(int* input_dims_data, const dataT* input_data,
               int* begin_dims_data, const shapeT* begin_data,
               int* size_dims_data, const shapeT* size_data,
               int* output_dims_data, const dataT* expected_output_data,
               dataT* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* begin_dims = IntArrayFromInts(begin_dims_data);
  AnetRuntimeIntArray* size_dims = IntArrayFromInts(size_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input_data, input_dims),
      CreateTensor(begin_data, begin_dims),
      CreateTensor(size_data, size_dims),
      CreateTensor(output_data, output_dims),
  };

  int inputs_array_data[] = {3, 0, 1, 2};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 3};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_SLICE();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_dims_count; ++i) {
    EXPECT_EQ(expected_output_data[i], output_data[i]);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(SliceTest, In1D) {
  int input_shape[] = {1, 4};
  float input_values[] = {1, 2, 3, 4};
  int begin_shape[] = {1, 1};
  int32_t begin_values[] = {1};
  int size_shape[] = {1, 1};
  int32_t size_values[] = {2};
  int output_shape[] = {1, 2};
  float expected_output_data[] = {2, 3};
  float output_data[2];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, In2D) {
  int input_shape[] = {2, 2, 3};
  float input_values[] = {1, 2, 3, 4, 5, 6};
  int begin_shape[] = {1, 2};
  int32_t begin_values[] = {1, 0};
  int size_shape[] = {1, 2};
  int32_t size_values[] = {1, 2};
  int output_shape[] = {1, 2};
  float expected_output_data[] = {4, 5};
  float output_data[2];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, In3D) {
  int input_shape[] = {3, 2, 3, 2};
  float input_values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  int begin_shape[] = {1, 3};
  int32_t begin_values[] = {0, 0, 0};
  int size_shape[] = {1, 3};
  int32_t size_values[] = {2, 3, 2};
  int output_shape[] = {3, 2, 3, 2};
  float expected_output_data[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  float output_data[12];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, In5D) {
  int input_shape[] = {5, 5, 1, 1, 1, 1};
  float input_values[] = {1, 2, 3, 4, 5};
  int begin_shape[] = {1, 5};
  int32_t begin_values[] = {1, 0, 0, 0, 0};
  int size_shape[] = {1, 5};
  int32_t size_values[] = {3, 1, 1, 1, 1};
  int output_shape[] = {5, 3, 1, 1, 1, 1};
  float expected_output_data[] = {2, 3, 4};
  float output_data[3];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, InputFloat) {
  int input_shape[] = {4, 4, 1, 1, 1};
  float input_values[] = {1, 2, 3, 4};
  int begin_shape[] = {1, 4};
  int32_t begin_values[] = {1, 0, 0, 0};
  int size_shape[] = {1, 4};
  int32_t size_values[] = {3, 1, 1, 1};
  int output_shape[] = {4, 3, 1, 1, 1};
  float expected_output_data[] = {2, 3, 4};
  float output_data[3];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, IndexInt64) {
  int input_shape[] = {4, 4, 1, 1, 1};
  float input_values[] = {1, 2, 3, 4};
  int begin_shape[] = {1, 4};
  int64_t begin_values[] = {1, 0, 0, 0};
  int size_shape[] = {1, 4};
  int64_t size_values[] = {3, 1, 1, 1};
  int output_shape[] = {4, 3, 1, 1, 1};
  float expected_output_data[] = {2, 3, 4};
  float output_data[3];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

// See these test cases under:
// removed-link
TEST(SliceTest, InputInteger1) {
  int input_shape[] = {4, 3, 2, 3, 1};
  int32_t input_values[] = {1, 1, 1, 2, 2, 2, 3, 3, 3,
                            4, 4, 4, 5, 5, 5, 6, 6, 6};
  int begin_shape[] = {1, 4};
  int32_t begin_values[] = {1, 0, 0, 0};
  int size_shape[] = {1, 4};
  int32_t size_values[] = {1, 1, 3, 1};
  int output_shape[] = {4, 1, 1, 3, 1};
  int32_t expected_output_data[] = {3, 3, 3};
  int32_t output_data[3];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, InputInteger2) {
  int input_shape[] = {4, 3, 2, 3, 1};
  int32_t input_values[] = {1, 1, 1, 2, 2, 2, 3, 3, 3,
                            4, 4, 4, 5, 5, 5, 6, 6, 6};
  int begin_shape[] = {1, 4};
  int32_t begin_values[] = {1, 0, 0, 0};
  int size_shape[] = {1, 4};
  int32_t size_values[] = {1, 2, 3, 1};
  int output_shape[] = {4, 1, 2, 3, 1};
  int32_t expected_output_data[] = {3, 3, 3, 4, 4, 4};
  int32_t output_data[6];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, InputInteger3) {
  int input_shape[] = {4, 3, 2, 3, 1};
  int32_t input_values[] = {1, 1, 1, 2, 2, 2, 3, 3, 3,
                            4, 4, 4, 5, 5, 5, 6, 6, 6};
  int begin_shape[] = {1, 4};
  int32_t begin_values[] = {1, 0, 0, 0};
  int size_shape[] = {1, 4};
  int32_t size_values[] = {2, 1, 3, 1};
  int output_shape[] = {4, 2, 1, 3, 1};
  int32_t expected_output_data[] = {3, 3, 3, 5, 5, 5};
  int32_t output_data[6];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, SizeMinus1) {
  int input_shape[] = {4, 3, 2, 3, 1};
  int32_t input_values[] = {1, 1, 1, 2, 2, 2, 3, 3, 3,
                            4, 4, 4, 5, 5, 5, 6, 6, 6};
  int begin_shape[] = {1, 4};
  int32_t begin_values[] = {1, 0, 0, 0};
  int size_shape[] = {1, 4};
  int32_t size_values[] = {2, 1, -1, 1};
  int output_shape[] = {4, 2, 1, 3, 1};
  int32_t expected_output_data[] = {3, 3, 3, 5, 5, 5};
  int32_t output_data[6];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, BeginNonZeroSizeMinus1Axis1) {
  int input_shape[] = {4, 3, 3, 2, 1};
  int32_t input_values[] = {1, 1, 2, 2, 3, 3, 4, 4, 5,
                            5, 6, 6, 7, 7, 8, 8, 9, 9};
  int begin_shape[] = {1, 4};
  int32_t begin_values[] = {1, 1, 0, 0};
  int size_shape[] = {1, 4};
  int32_t size_values[] = {2, -1, 1, 1};
  int output_shape[] = {4, 2, 2, 1, 1};
  int32_t expected_output_data[] = {5, 6, 8, 9};
  int32_t output_data[4];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, BeginNonZeroSizeMinus1Axis2) {
  int input_shape[] = {4, 3, 2, 3, 1};
  int32_t input_values[] = {1, 1, 1, 2, 2, 2, 3, 3, 3,
                            4, 4, 4, 5, 5, 5, 6, 6, 6};
  int begin_shape[] = {1, 4};
  int32_t begin_values[] = {1, 0, 1, 0};
  int size_shape[] = {1, 4};
  int32_t size_values[] = {2, 1, -1, 1};
  int output_shape[] = {4, 2, 1, 2, 1};
  int32_t expected_output_data[] = {3, 3, 5, 5};
  int32_t output_data[4];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, BeginNonZeroSizeMinus1Axis3) {
  int input_shape[] = {4, 3, 1, 2, 3};
  int32_t input_values[] = {1, 1, 1, 2, 2, 2, 3, 3, 3,
                            4, 4, 4, 5, 5, 5, 6, 6, 6};
  int begin_shape[] = {1, 4};
  int32_t begin_values[] = {1, 0, 0, 1};
  int size_shape[] = {1, 4};
  int32_t size_values[] = {2, 1, 1, -1};
  int output_shape[] = {4, 2, 1, 1, 2};
  int32_t expected_output_data[] = {3, 3, 5, 5};
  int32_t output_data[4];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, SliceInt8) {
  int input_shape[] = {4, 3, 2, 3, 1};
  int8_t input_values[] = {1, 1, 1, 2, 2, 2, 3, 3, 3,
                           4, 4, 4, 5, 5, 5, 6, 6, 6};
  int begin_shape[] = {1, 4};
  int32_t begin_values[] = {1, 0, 0, 0};
  int size_shape[] = {1, 4};
  int32_t size_values[] = {2, 1, -1, 1};
  int output_shape[] = {4, 2, 1, 3, 1};
  int8_t expected_output_data[] = {3, 3, 3, 5, 5, 5};
  int8_t output_data[6];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, SliceInt16) {
  int input_shape[] = {4, 3, 2, 3, 1};
  int16_t input_values[] = {1, 1, 1, 2, 2, 2, 3, 3, 3,
                            4, 4, 4, 5, 5, 5, 6, 6, 6};
  int begin_shape[] = {1, 4};
  int32_t begin_values[] = {1, 0, 0, 0};
  int size_shape[] = {1, 4};
  int32_t size_values[] = {2, 1, -1, 1};
  int output_shape[] = {4, 2, 1, 3, 1};
  int16_t expected_output_data[] = {3, 3, 3, 5, 5, 5};
  int16_t output_data[6];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

TEST(SliceTest, SliceBool) {
  int input_shape[] = {4, 3, 2, 3, 1};
  bool input_values[] = {false, false, false, false, false, false,
                         true,  false, true,  false, false, false,
                         false, false, true,  false, false, false};
  int begin_shape[] = {1, 4};
  int32_t begin_values[] = {1, 0, 0, 0};
  int size_shape[] = {1, 4};
  int32_t size_values[] = {2, 1, -1, 1};
  int output_shape[] = {4, 2, 1, 3, 1};
  bool expected_output_data[] = {true, false, true, false, false, true};
  bool output_data[6];

  anet_runtime::testing::TestSlice(input_shape, input_values, begin_shape,
                             begin_values, size_shape, size_values,
                             output_shape, expected_output_data, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
