#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

AnetRuntimeTensor TestCreateTensor(const float* data, AnetRuntimeIntArray* dims) {
  return CreateTensor(data, dims);
}

AnetRuntimeTensor TestCreateTensor(const int8_t* data, AnetRuntimeIntArray* dims) {
  return CreateQuantizedTensor(data, dims, -128, 127);
}

template <typename T>
AnetRuntimeStatus ValidateGoldens(AnetRuntimeTensor* tensors, int tensors_size,
                             const T* expected_output_data, T* output_data,
                             int output_length,
                             AnetRuntimeResizeBilinearParams* params,
                             float tolerance = 1e-5) {
  int inputs_array_data[] = {2, 0, 1};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 2};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = Register_RESIZE_BILINEAR();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, params);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_length; ++i) {
    EXPECT_NEAR(expected_output_data[i], output_data[i], tolerance);
  }

  return kAnetRuntimeOk;
}

template <typename T>
void TestResizeBilinear(int* input_dims_data, const T* input_data,
                        const int32_t* expected_size_data,
                        const T* expected_output_data, int* output_dims_data,
                        T* output_data, AnetRuntimeResizeBilinearParams* params,
                        float tolerance = 1e-5) {
  int expected_size_dims_data[] = {1, 2};
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* expected_size_dims =
      IntArrayFromInts(expected_size_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  const int output_dims_count = ElementCount(*output_dims);

  // Hack to pass ConstantTensor check in prepare
  AnetRuntimeTensor t = CreateTensor(expected_size_data, expected_size_dims);
  t.allocation_type = kAnetRuntimeMmapRo;

  constexpr int tensors_size = 3;
  AnetRuntimeTensor tensors[tensors_size]{
      TestCreateTensor(input_data, input_dims),
      t,
      TestCreateTensor(output_data, output_dims),
  };

  EXPECT_EQ(kAnetRuntimeOk,
            ValidateGoldens(tensors, tensors_size, expected_output_data,
                            output_data, output_dims_count, params, tolerance));
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(ResizeBilinearTest, HorizontalResize) {
  int input_dims[] = {4, 1, 1, 2, 1};
  const float input_data[] = {3, 6};
  const int32_t expected_size_data[] = {1, 3};
  const float expected_output_data[] = {3, 5, 6};
  int output_dims[] = {4, 1, 1, 3, 1};
  float output_data[3];

  AnetRuntimeResizeBilinearParams params = {
      false, /*align_corners*/
      false  /*half pixel centers*/
  };

  anet_runtime::testing::TestResizeBilinear(input_dims, input_data,
                                      expected_size_data, expected_output_data,
                                      output_dims, output_data, &params);
}

TEST(ResizeBilinearTest, HorizontalResizeInt8) {
  int input_dims[] = {4, 1, 1, 2, 1};
  const int8_t input_data[] = {3, 6};
  const int32_t expected_size_data[] = {1, 3};
  const int8_t expected_output_data[] = {3, 5, 6};
  int output_dims[] = {4, 1, 1, 3, 1};
  int8_t output_data[3];

  AnetRuntimeResizeBilinearParams params = {
      false, /*align_corners*/
      false  /*half pixel centers*/
  };

  anet_runtime::testing::TestResizeBilinear<int8_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data, &params);
}

TEST(ResizeBilinearTest, VerticalResize) {
  int input_dims[] = {4, 1, 2, 1, 1};
  const float input_data[] = {3, 9};
  const int32_t expected_size_data[] = {3, 1};
  const float expected_output_data[] = {3, 7, 9};
  int output_dims[] = {4, 1, 3, 1, 1};
  float output_data[3];

  AnetRuntimeResizeBilinearParams params = {
      false, /*align_corners*/
      false  /*half pixel centers*/
  };

  anet_runtime::testing::TestResizeBilinear(input_dims, input_data,
                                      expected_size_data, expected_output_data,
                                      output_dims, output_data, &params);
}

TEST(ResizeBilinearTest, VerticalResizeInt8) {
  int input_dims[] = {4, 1, 2, 1, 1};
  const int8_t input_data[] = {3, 9};
  const int32_t expected_size_data[] = {3, 1};
  const int8_t expected_output_data[] = {3, 7, 9};
  int output_dims[] = {4, 1, 3, 1, 1};
  int8_t output_data[3];

  AnetRuntimeResizeBilinearParams params = {
      false, /*align_corners*/
      false  /*half pixel centers*/
  };

  anet_runtime::testing::TestResizeBilinear<int8_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data, &params);
}

TEST(ResizeBilinearTest, TwoDimensionalResize) {
  int input_dims[] = {4, 1, 2, 2, 1};
  const float input_data[] = {
      3,
      6,  //
      9,
      12,  //
  };
  const int32_t expected_size_data[] = {3, 3};
  const float expected_output_data[] = {
      3, 5,  6,   //
      7, 9,  10,  //
      9, 11, 12   //
  };

  int output_dims[] = {4, 1, 3, 3, 1};
  float output_data[9];

  AnetRuntimeResizeBilinearParams params = {
      false, /*align_corners*/
      false  /*half pixel centers*/
  };

  anet_runtime::testing::TestResizeBilinear(input_dims, input_data,
                                      expected_size_data, expected_output_data,
                                      output_dims, output_data, &params);
}

TEST(ResizeBilinearTest, TwoDimensionalResizeInt8) {
  int input_dims[] = {4, 1, 2, 2, 1};
  const int8_t input_data[] = {
      3,
      6,  //
      9,
      12,  //
  };
  const int32_t expected_size_data[] = {3, 3};
  const int8_t expected_output_data[] = {
      3, 5,  6,   //
      7, 9,  10,  //
      9, 11, 12,  //
  };
  int output_dims[] = {4, 1, 3, 3, 1};
  int8_t output_data[9];

  AnetRuntimeResizeBilinearParams params = {
      false, /*align_corners*/
      false  /*half pixel centers*/
  };

  anet_runtime::testing::TestResizeBilinear<int8_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data, &params);
}

TEST(ResizeBilinearTest, TwoDimensionalResizeWithTwoBatches) {
  int input_dims[] = {4, 2, 2, 2, 1};
  const float input_data[] = {
      3,  6,   //
      9,  12,  //
      4,  10,  //
      10, 16   //
  };
  const int32_t expected_size_data[] = {3, 3};
  const float expected_output_data[] = {
      3,  5,  6,   //
      7,  9,  10,  //
      9,  11, 12,  //
      4,  8,  10,  //
      8,  12, 14,  //
      10, 14, 16,  //
  };
  int output_dims[] = {4, 2, 3, 3, 1};
  float output_data[18];

  AnetRuntimeResizeBilinearParams params = {
      false, /*align_corners*/
      false  /*half pixel centers*/
  };

  anet_runtime::testing::TestResizeBilinear(input_dims, input_data,
                                      expected_size_data, expected_output_data,
                                      output_dims, output_data, &params);
}

TEST(ResizeBilinearTest, TwoDimensionalResizeWithTwoBatchesInt8) {
  int input_dims[] = {4, 2, 2, 2, 1};
  const int8_t input_data[] = {
      3,  6,   //
      9,  12,  //
      4,  10,  //
      12, 16   //
  };
  const int32_t expected_size_data[] = {3, 3};
  const int8_t expected_output_data[] = {
      3,  5,  6,   //
      7,  9,  10,  //
      9,  11, 12,  //
      4,  8,  10,  //
      9,  12, 13,  //
      12, 14, 16,  //
  };
  int output_dims[] = {4, 2, 3, 3, 1};
  int8_t output_data[18];

  AnetRuntimeResizeBilinearParams params = {
      false, /*align_corners*/
      false  /*half pixel centers*/
  };

  anet_runtime::testing::TestResizeBilinear<int8_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data, &params, /*tolerance=*/1);
}

TEST(ResizeBilinearTest, ThreeDimensionalResize) {
  int input_dims[] = {4, 1, 2, 2, 2};
  const float input_data[] = {
      3, 4,  6,  10,  //
      9, 10, 12, 16,  //
  };
  const int32_t expected_size_data[] = {3, 3};
  const float expected_output_data[] = {
      3, 4,  5,  8,  6,  10,  //
      7, 8,  9,  12, 10, 14,  //
      9, 10, 11, 14, 12, 16,  //
  };
  int output_dims[] = {4, 1, 3, 3, 2};
  float output_data[18];

  AnetRuntimeResizeBilinearParams params = {
      false, /*align_corners*/
      false  /*half pixel centers*/
  };

  anet_runtime::testing::TestResizeBilinear(input_dims, input_data,
                                      expected_size_data, expected_output_data,
                                      output_dims, output_data, &params);
}

TEST(ResizeBilinearTest, ThreeDimensionalResizeInt8) {
  int input_dims[] = {4, 1, 2, 2, 2};
  const int8_t input_data[] = {
      3,  4,  6,  10,  //
      10, 12, 14, 16,  //
  };
  const int32_t expected_size_data[] = {3, 3};
  const int8_t expected_output_data[] = {
      3,  4,  5,  8,  6,  10,  //
      7,  9,  10, 12, 11, 13,  //
      10, 12, 12, 14, 14, 16,  //
  };
  int output_dims[] = {4, 1, 3, 3, 2};
  int8_t output_data[18];

  AnetRuntimeResizeBilinearParams params = {
      false, /*align_corners*/
      false  /*half pixel centers*/
  };

  anet_runtime::testing::TestResizeBilinear<int8_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data, &params, /*tolerance=*/1);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
