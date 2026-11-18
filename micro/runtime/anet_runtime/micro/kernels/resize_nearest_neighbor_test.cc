#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

// Input data expects a 4-D tensor of [batch, height, width, channels]
// Output data should match input datas batch and channels
// Expected sizes should be a 1-D tensor with 2 elements: new_height & new_width
template <typename T>
void TestResizeNearestNeighbor(int* input_dims_data, const T* input_data,
                               const int32_t* expected_size_data,
                               const T* expected_output_data,
                               int* output_dims_data, T* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);

  int expected_size_dims_data[] = {1, 2};
  AnetRuntimeIntArray* expected_size_dims =
      IntArrayFromInts(expected_size_dims_data);

  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  int output_dims_count = ElementCount(*output_dims);

  constexpr int tensors_size = 3;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input_data, input_dims),
      CreateTensor(expected_size_data, expected_size_dims),
      CreateTensor(output_data, output_dims),
  };

  tensors[1].allocation_type = kAnetRuntimeMmapRo;

  AnetRuntimeResizeNearestNeighborParams builtin_data = {false, false};

  int inputs_array_data[] = {2, 0, 1};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 2};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = Register_RESIZE_NEAREST_NEIGHBOR();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, &builtin_data);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  // compare results
  for (int i = 0; i < output_dims_count; ++i) {
    EXPECT_EQ(expected_output_data[i], output_data[i]);
  }
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(ResizeNearestNeighborTest, HorizontalResize) {
  int input_dims[] = {4, 1, 1, 2, 1};
  const float input_data[] = {3, 6};
  const int32_t expected_size_data[] = {1, 3};
  const float expected_output_data[] = {3, 3, 6};
  int output_dims[] = {4, 1, 1, 3, 1};
  float output_data[3];

  anet_runtime::testing::TestResizeNearestNeighbor<float>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, HorizontalResizeInt8) {
  int input_dims[] = {4, 1, 1, 2, 1};
  const int8_t input_data[] = {-3, 6};
  const int32_t expected_size_data[] = {1, 3};
  const int8_t expected_output_data[] = {-3, -3, 6};
  int output_dims[] = {4, 1, 1, 3, 1};
  int8_t output_data[3];

  anet_runtime::testing::TestResizeNearestNeighbor<int8_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, HorizontalResizeInt16) {
  int input_dims[] = {4, 1, 1, 2, 1};
  const int16_t input_data[] = {-3, 6};
  const int32_t expected_size_data[] = {1, 3};
  const int16_t expected_output_data[] = {-3, -3, 6};
  int output_dims[] = {4, 1, 1, 3, 1};
  int16_t output_data[3];

  anet_runtime::testing::TestResizeNearestNeighbor<int16_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, VerticalResize) {
  int input_dims[] = {4, 1, 2, 1, 1};
  const float input_data[] = {3, 9};
  const int32_t expected_size_data[] = {3, 1};
  const float expected_output_data[] = {3, 3, 9};
  int output_dims[] = {4, 1, 3, 1, 1};
  float output_data[3];

  anet_runtime::testing::TestResizeNearestNeighbor<float>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, VerticalResizeInt8) {
  int input_dims[] = {4, 1, 2, 1, 1};
  const int8_t input_data[] = {3, -9};
  const int32_t expected_size_data[] = {3, 1};
  const int8_t expected_output_data[] = {3, 3, -9};
  int output_dims[] = {4, 1, 3, 1, 1};
  int8_t output_data[3];

  anet_runtime::testing::TestResizeNearestNeighbor<int8_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, VerticalResizeInt16) {
  int input_dims[] = {4, 1, 2, 1, 1};
  const int16_t input_data[] = {3, -9};
  const int32_t expected_size_data[] = {3, 1};
  const int16_t expected_output_data[] = {3, 3, -9};
  int output_dims[] = {4, 1, 3, 1, 1};
  int16_t output_data[3];

  anet_runtime::testing::TestResizeNearestNeighbor<int16_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, TwoDimensionalResize) {
  int input_dims[] = {4, 1, 2, 2, 1};
  const float input_data[] = {
      3,
      6,  //
      9,
      12,  //
  };
  const int32_t expected_size_data[] = {3, 3};
  const float expected_output_data[] = {
      3, 3, 6,  //
      3, 3, 6,  //
      9, 9, 12  //
  };

  int output_dims[] = {4, 1, 3, 3, 1};
  float output_data[9];

  anet_runtime::testing::TestResizeNearestNeighbor<float>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, TwoDimensionalResizeInt8) {
  int input_dims[] = {4, 1, 2, 2, 1};
  const int8_t input_data[] = {
      3,
      -6,  //
      9,
      12,  //
  };
  const int32_t expected_size_data[] = {3, 3};
  const int8_t expected_output_data[] = {
      3, 3, -6,  //
      3, 3, -6,  //
      9, 9, 12,  //
  };
  int output_dims[] = {4, 1, 3, 3, 1};
  int8_t output_data[9];

  anet_runtime::testing::TestResizeNearestNeighbor<int8_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, TwoDimensionalResizeInt16) {
  int input_dims[] = {4, 1, 2, 2, 1};
  const int16_t input_data[] = {
      3,
      -6,  //
      9,
      12,  //
  };
  const int32_t expected_size_data[] = {3, 3};
  const int16_t expected_output_data[] = {
      3, 3, -6,  //
      3, 3, -6,  //
      9, 9, 12,  //
  };
  int output_dims[] = {4, 1, 3, 3, 1};
  int16_t output_data[9];

  anet_runtime::testing::TestResizeNearestNeighbor<int16_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, TwoDimensionalResizeWithTwoBatches) {
  int input_dims[] = {4, 2, 2, 2, 1};
  const float input_data[] = {
      3,  6,   //
      9,  12,  //
      4,  10,  //
      10, 16   //
  };
  const int32_t expected_size_data[] = {3, 3};
  const float expected_output_data[] = {
      3,  3,  6,   //
      3,  3,  6,   //
      9,  9,  12,  //
      4,  4,  10,  //
      4,  4,  10,  //
      10, 10, 16,  //
  };
  int output_dims[] = {4, 2, 3, 3, 1};
  float output_data[18];

  anet_runtime::testing::TestResizeNearestNeighbor<float>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, TwoDimensionalResizeWithTwoBatchesInt8) {
  int input_dims[] = {4, 2, 2, 2, 1};
  const int8_t input_data[] = {
      3,  6,    //
      9,  -12,  //
      -4, 10,   //
      10, 16    //
  };
  const int32_t expected_size_data[] = {3, 3};
  const int8_t expected_output_data[] = {
      3,  3,  6,    //
      3,  3,  6,    //
      9,  9,  -12,  //
      -4, -4, 10,   //
      -4, -4, 10,   //
      10, 10, 16,   //
  };
  int output_dims[] = {4, 2, 3, 3, 1};
  int8_t output_data[18];

  anet_runtime::testing::TestResizeNearestNeighbor<int8_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, TwoDimensionalResizeWithTwoBatchesInt16) {
  int input_dims[] = {4, 2, 2, 2, 1};
  const int16_t input_data[] = {
      3,  6,    //
      9,  -12,  //
      -4, 10,   //
      10, 16    //
  };
  const int32_t expected_size_data[] = {3, 3};
  const int16_t expected_output_data[] = {
      3,  3,  6,    //
      3,  3,  6,    //
      9,  9,  -12,  //
      -4, -4, 10,   //
      -4, -4, 10,   //
      10, 10, 16,   //
  };
  int output_dims[] = {4, 2, 3, 3, 1};
  int16_t output_data[18];

  anet_runtime::testing::TestResizeNearestNeighbor<int16_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, ThreeDimensionalResize) {
  int input_dims[] = {4, 1, 2, 2, 2};
  const float input_data[] = {
      3, 4,  6,  10,  //
      9, 10, 12, 16,  //
  };
  const int32_t expected_size_data[] = {3, 3};
  const float expected_output_data[] = {
      3, 4,  3, 4,  6,  10,  //
      3, 4,  3, 4,  6,  10,  //
      9, 10, 9, 10, 12, 16,  //
  };
  int output_dims[] = {4, 1, 3, 3, 2};
  float output_data[18];

  anet_runtime::testing::TestResizeNearestNeighbor<float>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, ThreeDimensionalResizeInt8) {
  int input_dims[] = {4, 1, 2, 2, 2};
  const int8_t input_data[] = {
      3,  4,  -6,  10,  //
      10, 12, -14, 16,  //
  };
  const int32_t expected_size_data[] = {3, 3};
  const int8_t expected_output_data[] = {
      3,  4,  3,  4,  -6,  10,  //
      3,  4,  3,  4,  -6,  10,  //
      10, 12, 10, 12, -14, 16,  //
  };
  int output_dims[] = {4, 1, 3, 3, 2};
  int8_t output_data[18];

  anet_runtime::testing::TestResizeNearestNeighbor<int8_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

TEST(ResizeNearestNeighborTest, ThreeDimensionalResizeInt16) {
  int input_dims[] = {4, 1, 2, 2, 2};
  const int16_t input_data[] = {
      3,  4,  -6,  10,  //
      10, 12, -14, 16,  //
  };
  const int32_t expected_size_data[] = {3, 3};
  const int16_t expected_output_data[] = {
      3,  4,  3,  4,  -6,  10,  //
      3,  4,  3,  4,  -6,  10,  //
      10, 12, 10, 12, -14, 16,  //
  };
  int output_dims[] = {4, 1, 3, 3, 2};
  int16_t output_data[18];

  anet_runtime::testing::TestResizeNearestNeighbor<int16_t>(
      input_dims, input_data, expected_size_data, expected_output_data,
      output_dims, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
