#include <stdint.h>

#include <initializer_list>

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

// TODO(b/162356196): Cleanup this unit test more.

template <typename T>
void ValidateReshapeGoldens(AnetRuntimeTensor* tensors, int tensors_size,
                            AnetRuntimeIntArray* inputs_array,
                            AnetRuntimeIntArray* outputs_array,
                            const T* expected_output,
                            const size_t expected_output_len,
                            int* expected_dims, const size_t expected_dims_len,
                            bool expect_failure) {
  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_RESHAPE();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             /*builtin_data=*/nullptr);

  if (expect_failure) {
    EXPECT_NE(kAnetRuntimeOk, runner.InitAndPrepare());
    return;
  }

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  AnetRuntimeTensor* output_tensor = &tensors[outputs_array->data[0]];
  const T* output_data = anet_runtime::micro::GetTensorData<T>(output_tensor);
  for (size_t i = 0; i < expected_output_len; ++i) {
    EXPECT_NEAR(expected_output[i], output_data[i], 1e-5f);
  }
  EXPECT_EQ(expected_dims_len, static_cast<size_t>(output_tensor->dims->size));
  for (size_t i = 0; i < expected_dims_len; ++i) {
    EXPECT_EQ(expected_dims[i], output_tensor->dims->data[i]);
  }
}

template <typename T>
void TestReshapeWithShape(AnetRuntimeTensor* input_tensor,
                          AnetRuntimeTensor* shape_tensor,
                          AnetRuntimeTensor* output_tensor, const T* expected_output,
                          const size_t expected_output_len, int* expected_dims,
                          const size_t expected_dims_len, bool expect_failure) {
  constexpr int inputs_size = 2;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size];
  tensors[0] = *input_tensor;
  tensors[1] = *shape_tensor;
  tensors[2] = *output_tensor;

  alignas(MicroArenaBufferAlignment()) int inputs_data[] = {2, 0, 1};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_data);
  alignas(MicroArenaBufferAlignment()) int outputs_data[] = {1, 2};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_data);

  ValidateReshapeGoldens(tensors, tensors_size, inputs_array, outputs_array,
                         expected_output, expected_output_len, expected_dims,
                         expected_dims_len, expect_failure);
}

// If expected output is empty, the test is expected to fail.
template <typename T>
void TestReshapeWithoutShape(AnetRuntimeTensor* input_tensor,
                             AnetRuntimeTensor* output_tensor,
                             const T* expected_output,
                             const size_t expected_output_len,
                             int* expected_dims, const size_t expected_dims_len,
                             bool expect_failure) {
  constexpr int inputs_size = 1;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size];
  tensors[0] = *input_tensor;
  tensors[1] = *output_tensor;

  alignas(MicroArenaBufferAlignment()) int inputs_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_data);
  alignas(MicroArenaBufferAlignment()) int outputs_data[] = {1, 1};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_data);

  ValidateReshapeGoldens(tensors, tensors_size, inputs_array, outputs_array,
                         expected_output, expected_output_len, expected_dims,
                         expected_dims_len, expect_failure);
}

void TestReshape(int* input_dims_data, const float* input_data,
                 int* shape_dims_data, const int32_t* shape_data,
                 int* output_dims_data, float* output_data,
                 const float* expected_output, const size_t expected_output_len,
                 int* expected_dims, const size_t expected_dims_len,
                 bool expect_failure = false) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* shape_dims = IntArrayFromInts(shape_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  AnetRuntimeTensor input_tensor = CreateTensor(input_data, input_dims);
  AnetRuntimeTensor shape_tensor = CreateTensor(shape_data, shape_dims);
  AnetRuntimeTensor output_tensor = CreateTensor(output_data, output_dims);

  TestReshapeWithShape(&input_tensor, &shape_tensor, &output_tensor,
                       expected_output, expected_output_len, expected_dims,
                       expected_dims_len, expect_failure);
}

template <typename T>
void TestReshapeQuantized(int* input_dims_data, const T* input_data,
                          int* shape_dims_data, const int32_t* shape_data,
                          int* output_dims_data, T* output_data,
                          const T* expected_output,
                          const size_t expected_output_len, int* expected_dims,
                          const size_t expected_dims_len,
                          bool expect_failure = false) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* shape_dims = IntArrayFromInts(shape_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  AnetRuntimeTensor input_tensor = CreateQuantizedTensor(
      input_data, input_dims, /*scale=*/1.f, /*zero_point=*/0);
  AnetRuntimeTensor shape_tensor = CreateTensor(shape_data, shape_dims);
  AnetRuntimeTensor output_tensor = CreateQuantizedTensor(
      output_data, output_dims, /*scale=*/1.f, /*zero_point=*/0);

  TestReshapeWithShape(&input_tensor, &shape_tensor, &output_tensor,
                       expected_output, expected_output_len, expected_dims,
                       expected_dims_len, expect_failure);
}
}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(ReshapeTest, ReshapeWithMismatchedDimensionsShouldFail) {
  float output_data[32];
  int input_dims[] = {4, 1, 2, 4, 1};
  const float input_data[] = {3};
  int shape_dims[] = {1, 2};
  const int32_t shape_int32[] = {2, 1};
  int output_dims[] = {2, 2, 1};
  const int golden_output_len = 0;
  const float golden_output[1] = {0};
  const int golden_dims_len = 0;
  int golden_dims[1] = {0};
  anet_runtime::testing::TestReshape(
      input_dims, input_data, shape_dims, shape_int32, output_dims, output_data,
      golden_output, golden_output_len, golden_dims, golden_dims_len, true);
}

TEST(ReshapeTest, ReshapeWithManyDimensionsShouldSucceed) {
  float output_data[32];
  int input_dims[] = {9, 1, 1, 2, 1, 1, 1, 1, 1, 1};
  const float input[] = {3, 2};
  int shape_dims[] = {1, 9};
  const int32_t shape_int32[] = {1, 1, 1, 1, 1, 1, 1, 1, 2};
  int output_dims[] = {9, 1, 1, 1, 1, 1, 1, 1, 1, 2};
  const int golden_output_len = 2;
  const float golden_output[] = {3, 2};
  const int golden_dims_len = 9;
  int golden_dims[] = {1, 1, 1, 1, 1, 1, 1, 1, 2};
  anet_runtime::testing::TestReshape(
      input_dims, input, shape_dims, shape_int32, output_dims, output_data,
      golden_output, golden_output_len, golden_dims, golden_dims_len, false);
}

TEST(ReshapeTest, ReshapeWithTooManySpecialDimensionsShouldFail) {
  float output_data[32];
  int input_dims[] = {4, 1, 2, 4, 11};
  const float input[] = {3};
  int shape_dims[] = {1, 4};
  const int32_t shape_int32[] = {-1, -1, 2, 4};
  int output_dims[] = {4, -1, -1, 2, 4};
  const int golden_output_len = 2;
  const float golden_output[1] = {0};
  const int golden_dims_len = 9;
  int golden_dims[1] = {0};
  anet_runtime::testing::TestReshape(
      input_dims, input, shape_dims, shape_int32, output_dims, output_data,
      golden_output, golden_output_len, golden_dims, golden_dims_len, true);
}

// Create the model with a 2x2 shape. Processing still works because the new
// shape ends up being hardcoded as a flat vector.
TEST(ReshapeTest, ReshapeWithInvalidShapeShouldFail) {
  int input_dims_data[] = {3, 1, 2, 2};
  AnetRuntimeIntArray* input_dims =
      anet_runtime::testing::IntArrayFromInts(input_dims_data);
  const float input_data[] = {3.0f};
  auto input_tensor = anet_runtime::testing::CreateTensor(input_data, input_dims);
  float output_data[4];
  int output_dims_data[6] = {2, 2, 1, 2, 2, 1};
  AnetRuntimeIntArray* output_dims =
      anet_runtime::testing::IntArrayFromInts(output_dims_data);
  auto output_tensor = anet_runtime::testing::CreateTensor(output_data, output_dims);
  const int expected_output[1] = {0};
  const int expected_output_len = 0;
  int expected_dims[1] = {0};
  const int expected_dims_len = 0;
  anet_runtime::testing::TestReshapeWithoutShape(
      &input_tensor, &output_tensor, expected_output, expected_output_len,
      expected_dims, expected_dims_len, true);
}

TEST(ReshapeTest, ReshapeWithRegularShapesShouldSucceed) {
  float output_data_float[32];
  int8_t output_data_int8[32];
  uint8_t output_data_uint8[32];
  int16_t output_data_int16[32];
  int input_dims[] = {4, 1, 2, 4, 1};
  const float input_float[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int8_t input_int8[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const uint8_t input_uint8[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int16_t input_int16[] = {1, 2, 3, 4, 5, 6, 7, 8};
  int shape_dims[] = {1, 3};
  const int32_t shape_int32[] = {2, 2, 2};
  int output_dims[] = {3, 2, 2, 2};
  const int golden_output_len = 8;
  const float golden_output_float[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int8_t golden_output_int8[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const uint8_t golden_output_uint8[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int16_t golden_output_int16[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int golden_dims_len = 3;
  int golden_dims[] = {2, 2, 2};
  anet_runtime::testing::TestReshape(input_dims, input_float, shape_dims, shape_int32,
                               output_dims, output_data_float,
                               golden_output_float, golden_output_len,
                               golden_dims, golden_dims_len, false);
  anet_runtime::testing::TestReshapeQuantized(
      input_dims, input_int8, shape_dims, shape_int32, output_dims,
      output_data_int8, golden_output_int8, golden_output_len, golden_dims,
      golden_dims_len, false);
  anet_runtime::testing::TestReshapeQuantized(
      input_dims, input_uint8, shape_dims, shape_int32, output_dims,
      output_data_uint8, golden_output_uint8, golden_output_len, golden_dims,
      golden_dims_len, false);
  anet_runtime::testing::TestReshapeQuantized(
      input_dims, input_int16, shape_dims, shape_int32, output_dims,
      output_data_int16, golden_output_int16, golden_output_len, golden_dims,
      golden_dims_len, false);
}

// Stretch is not supported with TF Micro
TEST(ReshapeTest, ReshapeWithStretchDimensionShouldSucceed) {
  float output_data_float[32];
  int8_t output_data_int8[32];
  uint8_t output_data_uint8[32];
  int16_t output_data_int16[32];
  int input_dims[] = {4, 1, 2, 4, 1};
  const float input_float[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int8_t input_int8[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const uint8_t input_uint8[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int16_t input_int16[] = {1, 2, 3, 4, 5, 6, 7, 8};
  int shape_dims[] = {1, 3};
  const int32_t shape_int32[] = {2, 1, -1};
  int output_dims[] = {3, 2, 1, -1};
  const int golden_output_len = 8;
  const float golden_output_float[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int8_t golden_output_int8[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const uint8_t golden_output_uint8[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int16_t golden_output_int16[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int golden_dims_len = 3;
  int golden_dims[] = {2, 1, 4};
  anet_runtime::testing::TestReshape(input_dims, input_float, shape_dims, shape_int32,
                               output_dims, output_data_float,
                               golden_output_float, golden_output_len,
                               golden_dims, golden_dims_len, false);
  anet_runtime::testing::TestReshapeQuantized(
      input_dims, input_int8, shape_dims, shape_int32, output_dims,
      output_data_int8, golden_output_int8, golden_output_len, golden_dims,
      golden_dims_len, false);
  anet_runtime::testing::TestReshapeQuantized(
      input_dims, input_uint8, shape_dims, shape_int32, output_dims,
      output_data_uint8, golden_output_uint8, golden_output_len, golden_dims,
      golden_dims_len, false);
  anet_runtime::testing::TestReshapeQuantized(
      input_dims, input_int16, shape_dims, shape_int32, output_dims,
      output_data_int16, golden_output_int16, golden_output_len, golden_dims,
      golden_dims_len, false);
}

// Empty shape indicates scalar output.
TEST(ReshapeTest, ReshapeWithScalarOutputShouldSucceed) {
  float output_data_float[4];
  int8_t output_data_int8[4];
  uint8_t output_data_uint8[4];
  int input_dims[] = {1, 1};
  const float input_float[] = {3};
  const int8_t input_int8[] = {3};
  const uint8_t input_uint8[] = {3};
  int shape_dims[] = {0};
  const int32_t shape_int32[1] = {0};
  int output_dims[] = {0};
  const int golden_output_len = 1;
  const float golden_output_float[] = {3};
  const int8_t golden_output_int8[] = {3};
  const uint8_t golden_output_uint8[] = {3};
  const int golden_dims_len = 0;
  int golden_dims[1] = {0};
  anet_runtime::testing::TestReshape(input_dims, input_float, shape_dims, shape_int32,
                               output_dims, output_data_float,
                               golden_output_float, golden_output_len,
                               golden_dims, golden_dims_len, false);
  anet_runtime::testing::TestReshapeQuantized(
      input_dims, input_int8, shape_dims, shape_int32, output_dims,
      output_data_int8, golden_output_int8, golden_output_len, golden_dims,
      golden_dims_len, false);
  anet_runtime::testing::TestReshapeQuantized(
      input_dims, input_uint8, shape_dims, shape_int32, output_dims,
      output_data_uint8, golden_output_uint8, golden_output_len, golden_dims,
      golden_dims_len, false);
}

// Some old models specify '[0]' as the new shape, indicating that both input
// and output are scalars.
TEST(ReshapeTest, ReshapeWithLegacyScalarOutputShouldSucceed) {
  using anet_runtime::testing::CreateTensor;
  using anet_runtime::testing::IntArrayFromInts;

  int input_dims_data[] = {1, 1};
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  const float input_data[] = {3.0f};
  auto input_tensor = CreateTensor(input_data, input_dims);

  float output_data[1];
  int output_dims_data[2] = {1, 0};
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  auto output_tensor = CreateTensor(output_data, output_dims);

  int shape_dims_data[] = {1, 0};
  AnetRuntimeIntArray* shape_dims = IntArrayFromInts(shape_dims_data);

  const int32_t shape_data[] = {0};
  auto shape_tensor = anet_runtime::testing::CreateTensor(shape_data, shape_dims);
  const float expected_output_with_shape[1] = {0};
  const int expected_output_with_shape_len = 0;
  const float expected_output_no_shape[] = {3};
  const int expected_output_no_shape_len = 1;
  int expected_dims[1] = {0};
  const int expected_dims_len = 0;
  anet_runtime::testing::TestReshapeWithShape<float>(
      &input_tensor, &shape_tensor, &output_tensor, expected_output_with_shape,
      expected_output_with_shape_len, expected_dims, expected_dims_len, true);

  anet_runtime::testing::TestReshapeWithoutShape<float>(
      &input_tensor, &output_tensor, expected_output_no_shape,
      expected_output_no_shape_len, expected_dims, expected_dims_len, false);
}
ANET_RUNTIME_MICRO_TESTS_MAIN
