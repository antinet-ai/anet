#include "anet_runtime/micro/kernels/reduce.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

// Common 2D inputs, outputs and axis.
static const int kInputElements2D = 8;
static int kInputShape2D[] = {2, 2, 4};
static const float kInputData2D[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};

static int kAxisShape2D[] = {1, 1};
static const int32_t kAxisData2D[] = {1};

static const int kOutputElements2D = 2;
static int kOutputShape2D[] = {2, 1, 2};
static const float kGoldenData2D[] = {2.5, 6.5};

static const float kGoldenDataSum2D[] = {10.0, 26.0};

// Common 3D inputs, outputs and axis.
static const int kInputElements3D = 8;
static int kInputShape3D[] = {3, 2, 2, 2};
static const float kInputData3D[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};

static int kAxisShape3D[] = {1, 2};
static const int32_t kAxisData3D[] = {1, 2};

static const int kOutputElements3D = 2;
static int kOutputShape3D[] = {2, 1, 2};
static const float kGoldenData3D[] = {2.5, 6.5};

static const float kGoldenDataSum3D[] = {10.0, 26.0};

// Common 4D inputs, outputs and axis.
static const int kInputElements4D = 24;
static int kInputShape4D[] = {4, 2, 2, 3, 2};
static const float kInputData4D[] = {
    1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,  9.0,  10.0, 11.0, 12.0,
    13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};

static int kAxisShape4D[] = {1, 2};
static const int32_t kAxisData4D[] = {1, 2};

static const int kOutputElements4D = 4;
static int kOutputShape4D[] = {4, 2, 1, 1, 2};
static const float kGoldenData4D[] = {6, 7, 18, 19};

static const float kGoldenDataSum4D[] = {36, 42, 108, 114};

template <typename T>
AnetRuntimeStatus ValidateReduceGoldens(AnetRuntimeTensor* tensors, int tensors_size,
                                   const T* expected_output_data,
                                   T* output_data, int output_length,
                                   const ANET_MICRO_RUNTIMERegistration& registration,
                                   AnetRuntimeReducerParams* params,
                                   [[maybe_unused]] float tolerance = 1e-5) {
  int inputs_array_data[] = {2, 0, 1};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 2};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, params);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  if constexpr (std::is_same_v<T, bool>) {
    for (int i = 0; i < output_length; ++i) {
      EXPECT_EQ(expected_output_data[i], output_data[i]);
    }
  } else {
    for (int i = 0; i < output_length; ++i) {
      EXPECT_NEAR(expected_output_data[i], output_data[i], tolerance);
    }
  }
  return kAnetRuntimeOk;
}

template <typename T>
void TestReduceOp(int* input_dims_data, const T* input_data,
                  int* axis_dims_data, const int32_t* axis_data,
                  int* output_dims_data, T* output_data,
                  const T* expected_output_data,
                  const ANET_MICRO_RUNTIMERegistration& registration,
                  AnetRuntimeReducerParams* params, float tolerance = 1e-5) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* axis_dims = IntArrayFromInts(axis_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  constexpr int num_of_inputs = 2;   // input and axis
  constexpr int num_of_outputs = 1;  // output

  constexpr int tensors_size = num_of_inputs + num_of_outputs;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input_data, input_dims),
      CreateTensor(axis_data, axis_dims),
      CreateTensor(output_data, output_dims),
  };

  EXPECT_EQ(kAnetRuntimeOk,
            ValidateReduceGoldens(tensors, tensors_size, expected_output_data,
                                  output_data, output_dims_count, registration,
                                  params, tolerance));
}

template <typename T>
void TestReduceOpQuantized(int* input_dims_data, const float* input_data,
                           T* input_data_quant, float input_scale,
                           int input_zero_point, int* axis_dims_data,
                           const int32_t* axis_data, int* output_dims_data,
                           const float* expected_output_data,
                           T* output_data_quant, T* expected_output_data_quant,
                           float output_scale, int output_zero_point,
                           const ANET_MICRO_RUNTIMERegistration& registration,
                           AnetRuntimeReducerParams* params,
                           float tolerance = 0.01) {
  // Convert dimension arguments to AnetRuntimeArrays
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* axis_dims = IntArrayFromInts(axis_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  // Get number of elements in input and output tensors
  const int output_dims_count = ElementCount(*output_dims);

  // Initialize tensors
  constexpr int tensors_size = 3;
  AnetRuntimeTensor tensors[] = {
      CreateQuantizedTensor(input_data, input_data_quant, input_dims,
                            input_scale, input_zero_point),
      CreateTensor(axis_data, axis_dims),
      CreateQuantizedTensor(output_data_quant, output_dims, output_scale,
                            output_zero_point),
  };

  // Quantize expected output
  anet_runtime::Quantize(expected_output_data, expected_output_data_quant,
                   output_dims_count, output_scale, output_zero_point);

  EXPECT_EQ(kAnetRuntimeOk, ValidateReduceGoldens(
                           tensors, tensors_size, expected_output_data_quant,
                           output_data_quant, output_dims_count, registration,
                           params, tolerance));
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(ReduceTest, MeanFloat2DKeepDims) {
  float output_data[anet_runtime::testing::kOutputElements2D];

  AnetRuntimeReducerParams params = {true};

  anet_runtime::testing::TestReduceOp<float>(
      anet_runtime::testing::kInputShape2D, anet_runtime::testing::kInputData2D,
      anet_runtime::testing::kAxisShape2D, anet_runtime::testing::kAxisData2D,
      anet_runtime::testing::kOutputShape2D, output_data,
      anet_runtime::testing::kGoldenData2D, anet_runtime::Register_MEAN(), &params);
}

TEST(ReduceTest, MeanInt82DKeepDims) {
  int8_t expected_output_data_quant[anet_runtime::testing::kOutputElements2D];
  int8_t output_data_quant[anet_runtime::testing::kOutputElements2D];
  int8_t input_data_quant[anet_runtime::testing::kInputElements2D];

  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      anet_runtime::testing::kInputShape2D, anet_runtime::testing::kInputData2D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape2D, anet_runtime::testing::kAxisData2D,
      anet_runtime::testing::kOutputShape2D, anet_runtime::testing::kGoldenData2D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_MEAN(), &params, 1.0);
}

TEST(ReduceTest, MeanInt162DKeepDims) {
  int16_t expected_output_data_quant[anet_runtime::testing::kOutputElements2D];
  int16_t output_data_quant[anet_runtime::testing::kOutputElements2D];
  int16_t input_data_quant[anet_runtime::testing::kInputElements2D];

  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOpQuantized<int16_t>(
      anet_runtime::testing::kInputShape2D, anet_runtime::testing::kInputData2D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape2D, anet_runtime::testing::kAxisData2D,
      anet_runtime::testing::kOutputShape2D, anet_runtime::testing::kGoldenData2D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_MEAN(), &params, 1.0);
}

TEST(ReduceTest, MeanFloat3DKeepDims) {
  float output_data[anet_runtime::testing::kOutputElements3D];

  AnetRuntimeReducerParams params = {true};

  anet_runtime::testing::TestReduceOp<float>(
      anet_runtime::testing::kInputShape3D, anet_runtime::testing::kInputData3D,
      anet_runtime::testing::kAxisShape3D, anet_runtime::testing::kAxisData3D,
      anet_runtime::testing::kOutputShape3D, output_data,
      anet_runtime::testing::kGoldenData3D, anet_runtime::Register_MEAN(), &params);
}

TEST(ReduceTest, MeanInt83DKeepDims) {
  int8_t expected_output_data_quant[anet_runtime::testing::kOutputElements3D];
  int8_t output_data_quant[anet_runtime::testing::kOutputElements3D];
  int8_t input_data_quant[anet_runtime::testing::kInputElements3D];

  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      anet_runtime::testing::kInputShape3D, anet_runtime::testing::kInputData3D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape3D, anet_runtime::testing::kAxisData3D,
      anet_runtime::testing::kOutputShape3D, anet_runtime::testing::kGoldenData3D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_MEAN(), &params, 1.0);
}

TEST(ReduceTest, MeanInt163DKeepDims) {
  int16_t expected_output_data_quant[anet_runtime::testing::kOutputElements3D];
  int16_t output_data_quant[anet_runtime::testing::kOutputElements3D];
  int16_t input_data_quant[anet_runtime::testing::kInputElements3D];

  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOpQuantized<int16_t>(
      anet_runtime::testing::kInputShape3D, anet_runtime::testing::kInputData3D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape3D, anet_runtime::testing::kAxisData3D,
      anet_runtime::testing::kOutputShape3D, anet_runtime::testing::kGoldenData3D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_MEAN(), &params, 1.0);
}

TEST(ReduceTest, MeanFloat4DKeepDims) {
  float output_data[anet_runtime::testing::kOutputElements4D];

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOp<float>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      anet_runtime::testing::kOutputShape4D, output_data,
      anet_runtime::testing::kGoldenData4D, anet_runtime::Register_MEAN(), &params);
}

TEST(ReduceTest, MeanInt84DKeepDims) {
  int8_t expected_output_data_quant[anet_runtime::testing::kOutputElements4D];
  int8_t output_data_quant[anet_runtime::testing::kOutputElements4D];
  int8_t input_data_quant[anet_runtime::testing::kInputElements4D];

  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      anet_runtime::testing::kOutputShape4D, anet_runtime::testing::kGoldenData4D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_MEAN(), &params, 1.0);
}

TEST(ReduceTest, MeanInt164DKeepDims) {
  int16_t expected_output_data_quant[anet_runtime::testing::kOutputElements4D];
  int16_t output_data_quant[anet_runtime::testing::kOutputElements4D];
  int16_t input_data_quant[anet_runtime::testing::kInputElements4D];

  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOpQuantized<int16_t>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      anet_runtime::testing::kOutputShape4D, anet_runtime::testing::kGoldenData4D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_MEAN(), &params, 1.0);
}

TEST(ReduceTest, MeanFloat4DWithoutKeepDims) {
  int kOutputShape4D[] = {2, 2, 2};
  float output_data[anet_runtime::testing::kOutputElements4D];
  AnetRuntimeReducerParams params = {
      false  // keep_dims
  };

  anet_runtime::testing::TestReduceOp<float>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      kOutputShape4D, output_data, anet_runtime::testing::kGoldenData4D,
      anet_runtime::Register_MEAN(), &params);
}

TEST(ReduceTest, MeanInt84DWithoutKeepDims) {
  int8_t expected_output_data_quant[anet_runtime::testing::kOutputElements4D];
  int8_t output_data_quant[anet_runtime::testing::kOutputElements4D];
  int8_t input_data_quant[anet_runtime::testing::kInputElements4D];

  int kOutputShape4D[] = {2, 2, 2};
  AnetRuntimeReducerParams params = {
      false  // keep_dims
  };
  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      kOutputShape4D, anet_runtime::testing::kGoldenData4D, output_data_quant,
      expected_output_data_quant, output_scale, output_zero_point,
      anet_runtime::Register_MEAN(), &params, 1.0);
}

TEST(ReduceTest, MeanInt164DWithoutKeepDims) {
  int16_t expected_output_data_quant[anet_runtime::testing::kOutputElements4D];
  int16_t output_data_quant[anet_runtime::testing::kOutputElements4D];
  int16_t input_data_quant[anet_runtime::testing::kInputElements4D];

  int kOutputShape4D[] = {2, 2, 2};
  AnetRuntimeReducerParams params = {
      false  // keep_dims
  };
  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  anet_runtime::testing::TestReduceOpQuantized<int16_t>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      kOutputShape4D, anet_runtime::testing::kGoldenData4D, output_data_quant,
      expected_output_data_quant, output_scale, output_zero_point,
      anet_runtime::Register_MEAN(), &params, 1.0);
}

TEST(ReduceTest, MeanInt164DWithoutKeepDimsDifferentScaleAndZeroPoint) {
  int16_t expected_output_data_quant[anet_runtime::testing::kOutputElements4D];
  int16_t output_data_quant[anet_runtime::testing::kOutputElements4D];
  int16_t input_data_quant[anet_runtime::testing::kInputElements4D];

  int kOutputShape4D[] = {2, 2, 2};
  AnetRuntimeReducerParams params = {
      false  // keep_dims
  };
  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.7f;
  int output_zero_point = 0;

  anet_runtime::testing::TestReduceOpQuantized<int16_t>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      kOutputShape4D, anet_runtime::testing::kGoldenData4D, output_data_quant,
      expected_output_data_quant, output_scale, output_zero_point,
      anet_runtime::Register_MEAN(), &params, 1.0);
}

TEST(ReduceTest, MeanFloat4DWithoutKeepDimsWithPrecision) {
  int kInputShape4D[] = {4, 2, 2, 3, 1};
  const float kInputData4D[] = {1.0,  24.0, 13.0, 3.0,  9.0,  17.0,
                                11.0, 36.0, 14.0, 19.0, 17.0, 22.0};
  const int kOutputElements4D = 2;
  int kOutputShape4D[] = {2, 2, 1};
  const float kGoldenData4D[] = {11.166667, 19.833334};
  float output_data[kOutputElements4D];
  AnetRuntimeReducerParams params = {
      false  // keep_dims
  };

  anet_runtime::testing::TestReduceOp<float>(
      kInputShape4D, kInputData4D, anet_runtime::testing::kAxisShape4D,
      anet_runtime::testing::kAxisData4D, kOutputShape4D, output_data, kGoldenData4D,
      anet_runtime::Register_MEAN(), &params);
}

TEST(ReduceTest, FloatMaxOpTestNotKeepDims) {
  int input_shape[] = {3, 4, 3, 2};
  const float input_data[] = {1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,
                              9.0,  10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
                              17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};
  int axis_shape[] = {1, 4};
  const int32_t axis_data[] = {1, 0, -3, -3};
  int output_shape[] = {1, 2};
  const float expected_output_data[] = {23, 24};
  float output_data[2];

  AnetRuntimeReducerParams params = {false};

  anet_runtime::testing::TestReduceOp<float>(
      input_shape, input_data, axis_shape, axis_data, output_shape, output_data,
      expected_output_data, anet_runtime::Register_REDUCE_MAX(), &params);
}

TEST(ReduceTest, FloatMaxOpTestKeepDims) {
  int input_shape[] = {3, 4, 3, 2};
  const float input_data[] = {1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,
                              9.0,  10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
                              17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};
  int axis_shape[] = {1, 2};
  const int32_t axis_data[] = {0, 2};
  int output_shape[] = {1, 3};
  const float expected_output_data[] = {20, 22, 24};
  float output_data[3];

  AnetRuntimeReducerParams params = {true};

  anet_runtime::testing::TestReduceOp<float>(
      input_shape, input_data, axis_shape, axis_data, output_shape, output_data,
      expected_output_data, anet_runtime::Register_REDUCE_MAX(), &params);
}

TEST(ReduceTest, Int8MaxOpTestKeepDims) {
  int input_shape[] = {3, 1, 3, 2};
  const float input_data[] = {0.4, 0.2, 0.3, 0.4, 0.5, 0.6};
  int axis_shape[] = {1, 1};
  const int32_t axis_data[] = {1};
  int output_shape[] = {1, 2};
  const float expected_output_data[] = {0.5, 0.6};

  float input_scale = 2 / 255.0;
  int input_zp = 0;

  AnetRuntimeReducerParams params = {true};

  int8_t input_data_quant[6];
  int8_t output_data_quant[2];
  int8_t expected_output_data_quant[2];

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      input_shape, input_data, input_data_quant, input_scale, input_zp,
      axis_shape, axis_data, output_shape, expected_output_data,
      output_data_quant, expected_output_data_quant, input_scale, input_zp,
      anet_runtime::Register_REDUCE_MAX(), &params);
}

TEST(ReduceTest, Int8MaxOpTestWithoutKeepDims) {
  int input_shape[] = {3, 1, 3, 2};
  const float input_data[] = {0.4, 0.2, 0.3, 0.4, 0.5, 0.6};
  int axis_shape[] = {1, 1};
  const int32_t axis_data[] = {1};
  int output_shape[] = {1, 2};
  const float expected_output_data[] = {0.5, 0.6};

  float input_scale = 2 / 255.0;
  int input_zp = 0;
  float output_scale = 2 / 255.0;
  int output_zp = 0;

  AnetRuntimeReducerParams params = {false};

  int8_t input_data_quant[6];
  int8_t output_data_quant[2];
  int8_t expected_output_data_quant[2];

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      input_shape, input_data, input_data_quant, input_scale, input_zp,
      axis_shape, axis_data, output_shape, expected_output_data,
      output_data_quant, expected_output_data_quant, output_scale, output_zp,
      anet_runtime::Register_REDUCE_MAX(), &params);
}

TEST(ReduceTest, FloatMinOpTestNotKeepDims) {
  int input_shape[] = {3, 4, 3, 2};
  const float input_data[] = {1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,
                              9.0,  10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
                              17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};
  int axis_shape[] = {1, 4};
  const int32_t axis_data[] = {1, 0, -3, -3};
  int output_shape[] = {1, 2};
  const float expected_output_data[] = {1, 2};
  float output_data[2];

  AnetRuntimeReducerParams params = {false};

  anet_runtime::testing::TestReduceOp<float>(
      input_shape, input_data, axis_shape, axis_data, output_shape, output_data,
      expected_output_data, anet_runtime::Register_REDUCE_MIN(), &params);
}

TEST(ReduceTest, FloatMinOpTestKeepDims) {
  int input_shape[] = {3, 4, 3, 2};
  const float input_data[] = {1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,
                              9.0,  10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
                              17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};
  int axis_shape[] = {1, 2};
  const int32_t axis_data[] = {0, 2};
  int output_shape[] = {1, 3};
  const float expected_output_data[] = {1, 3, 5};
  float output_data[3];

  AnetRuntimeReducerParams params = {true};

  anet_runtime::testing::TestReduceOp<float>(
      input_shape, input_data, axis_shape, axis_data, output_shape, output_data,
      expected_output_data, anet_runtime::Register_REDUCE_MIN(), &params);
}

TEST(ReduceTest, Int8MinOpTestKeepDims) {
  int input_shape[] = {3, 1, 3, 2};
  const float input_data[] = {0.4, 0.2, 0.3, 0.4, 0.5, 0.6};
  int axis_shape[] = {1, 1};
  const int32_t axis_data[] = {1};
  int output_shape[] = {1, 2};
  const float expected_output_data[] = {0.3, 0.2};

  float input_scale = 2 / 255.0;
  int input_zp = 0;

  AnetRuntimeReducerParams params = {true};

  int8_t input_data_quant[6];
  int8_t output_data_quant[2];
  int8_t expected_output_data_quant[2];

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      input_shape, input_data, input_data_quant, input_scale, input_zp,
      axis_shape, axis_data, output_shape, expected_output_data,
      output_data_quant, expected_output_data_quant, input_scale, input_zp,
      anet_runtime::Register_REDUCE_MIN(), &params);
}

TEST(ReduceTest, Int8MinOpTestWithoutKeepDims) {
  int input_shape[] = {3, 1, 3, 2};
  const float input_data[] = {0.4, 0.2, 0.3, 0.4, 0.5, 0.6};
  int axis_shape[] = {1, 1};
  const int32_t axis_data[] = {1};
  int output_shape[] = {1, 2};
  const float expected_output_data[] = {0.3, 0.2};

  float input_scale = 2 / 255.0;
  int input_zp = 0;
  float output_scale = 2 / 255.0;
  int output_zp = 0;

  AnetRuntimeReducerParams params = {false};

  int8_t input_data_quant[6];
  int8_t output_data_quant[2];
  int8_t expected_output_data_quant[2];

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      input_shape, input_data, input_data_quant, input_scale, input_zp,
      axis_shape, axis_data, output_shape, expected_output_data,
      output_data_quant, expected_output_data_quant, output_scale, output_zp,
      anet_runtime::Register_REDUCE_MIN(), &params);
}

TEST(ReduceTest, MeanInt84DWithoutKeepDimsWithPrecision) {
  int kInputShape4D[] = {4, 2, 2, 3, 1};
  const float kInputData4D[] = {1.0,  24.0, 13.0, 3.0,  9.0,  17.0,
                                11.0, 36.0, 14.0, 19.0, 17.0, 22.0};
  int kOutputShape4D[] = {2, 2, 1};
  const float kGoldenData4D[] = {11.166667, 19.833334};
  AnetRuntimeReducerParams params = {
      false  // keep_dims
  };
  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  int8_t output_data_quant[2];
  int8_t expected_output_data_quant[2];
  int8_t input_data_quant[12];

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      kInputShape4D, kInputData4D, input_data_quant, input_scale,
      input_zero_point, anet_runtime::testing::kAxisShape4D,
      anet_runtime::testing::kAxisData4D, kOutputShape4D, kGoldenData4D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_MEAN(), &params, 1.0);
}

TEST(ReduceTest, SumFloatFlatten2ReduceDims) {
  int input_shape[] = {3, 4, 3, 2};
  int output_shape[] = {1, 4};
  int axis_shape[] = {1, 2};
  int32_t axis_data[] = {2, 1};
  float input_data[] = {1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,
                        9.0,  10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
                        17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};
  float expected_output[] = {21.0, 57.0, 93.0, 129.0};
  float actual_output_data[4];

  AnetRuntimeReducerParams params = {false};

  anet_runtime::testing::TestReduceOp<float>(
      input_shape, input_data, axis_shape, axis_data, output_shape,
      actual_output_data, expected_output, anet_runtime::Register_SUM(), &params);
}

TEST(ReduceTest, SumFloatFlatten2NonReduceDims) {
  int input_shape[] = {3, 4, 3, 2};
  int output_shape[] = {1, 12};
  int axis_shape[] = {1, 1};
  int32_t axis_data[] = {2};
  float input_data[] = {1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,
                        9.0,  10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
                        17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};
  float expected_output[] = {3.0,  7.0,  11.0, 15.0, 19.0, 23.0,
                             27.0, 31.0, 35.0, 39.0, 43.0, 47.0};
  float actual_output_data[12];

  AnetRuntimeReducerParams params = {false};

  anet_runtime::testing::TestReduceOp<float>(
      input_shape, input_data, axis_shape, axis_data, output_shape,
      actual_output_data, expected_output, anet_runtime::Register_SUM(), &params);
}

TEST(ReduceTest, SumFloatFlatten2MiddleDims) {
  int input_shape[] = {4, 2, 2, 3, 2};
  int output_shape[] = {2, 2, 2};
  int axis_shape[] = {1, 2};
  int32_t axis_data[] = {1, 2};
  float input_data[] = {1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,
                        9.0,  10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
                        17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};
  float expected_output[] = {36.0, 42.0, 108.0, 114.0};
  float actual_output_data[4];

  AnetRuntimeReducerParams params = {false};

  anet_runtime::testing::TestReduceOp<float>(
      input_shape, input_data, axis_shape, axis_data, output_shape,
      actual_output_data, expected_output, anet_runtime::Register_SUM(), &params);
}

TEST(ReduceTest, SumFloat2DKeepDims) {
  float output_data[anet_runtime::testing::kOutputElements2D];

  AnetRuntimeReducerParams params = {true};

  anet_runtime::testing::TestReduceOp<float>(
      anet_runtime::testing::kInputShape2D, anet_runtime::testing::kInputData2D,
      anet_runtime::testing::kAxisShape2D, anet_runtime::testing::kAxisData2D,
      anet_runtime::testing::kOutputShape2D, output_data,
      anet_runtime::testing::kGoldenDataSum2D, anet_runtime::Register_SUM(), &params);
}

TEST(ReduceTest, SumInt82DKeepDims) {
  int8_t expected_output_data_quant[anet_runtime::testing::kOutputElements2D];
  int8_t output_data_quant[anet_runtime::testing::kOutputElements2D];
  int8_t input_data_quant[anet_runtime::testing::kInputElements2D];

  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      anet_runtime::testing::kInputShape2D, anet_runtime::testing::kInputData2D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape2D, anet_runtime::testing::kAxisData2D,
      anet_runtime::testing::kOutputShape2D, anet_runtime::testing::kGoldenDataSum2D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_SUM(), &params, 1.0);
}

TEST(ReduceTest, SumInt162DKeepDims) {
  int16_t expected_output_data_quant[anet_runtime::testing::kOutputElements2D];
  int16_t output_data_quant[anet_runtime::testing::kOutputElements2D];
  int16_t input_data_quant[anet_runtime::testing::kInputElements2D];

  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOpQuantized<int16_t>(
      anet_runtime::testing::kInputShape2D, anet_runtime::testing::kInputData2D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape2D, anet_runtime::testing::kAxisData2D,
      anet_runtime::testing::kOutputShape2D, anet_runtime::testing::kGoldenDataSum2D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_SUM(), &params, 1.0);
}

TEST(ReduceTest, SumFloat3DKeepDims) {
  float output_data[anet_runtime::testing::kOutputElements3D];

  AnetRuntimeReducerParams params = {true};

  anet_runtime::testing::TestReduceOp<float>(
      anet_runtime::testing::kInputShape3D, anet_runtime::testing::kInputData3D,
      anet_runtime::testing::kAxisShape3D, anet_runtime::testing::kAxisData3D,
      anet_runtime::testing::kOutputShape3D, output_data,
      anet_runtime::testing::kGoldenDataSum3D, anet_runtime::Register_SUM(), &params);
}

TEST(ReduceTest, SumInt83DKeepDims) {
  int8_t expected_output_data_quant[anet_runtime::testing::kOutputElements3D];
  int8_t output_data_quant[anet_runtime::testing::kOutputElements3D];
  int8_t input_data_quant[anet_runtime::testing::kInputElements3D];

  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      anet_runtime::testing::kInputShape3D, anet_runtime::testing::kInputData3D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape3D, anet_runtime::testing::kAxisData3D,
      anet_runtime::testing::kOutputShape3D, anet_runtime::testing::kGoldenDataSum3D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_SUM(), &params, 1.0);
}

TEST(ReduceTest, SumInt163DKeepDims) {
  int16_t expected_output_data_quant[anet_runtime::testing::kOutputElements3D];
  int16_t output_data_quant[anet_runtime::testing::kOutputElements3D];
  int16_t input_data_quant[anet_runtime::testing::kInputElements3D];

  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOpQuantized<int16_t>(
      anet_runtime::testing::kInputShape3D, anet_runtime::testing::kInputData3D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape3D, anet_runtime::testing::kAxisData3D,
      anet_runtime::testing::kOutputShape3D, anet_runtime::testing::kGoldenDataSum3D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_SUM(), &params, 1.0);
}

TEST(ReduceTest, SumFloat4DKeepDims) {
  float output_data[anet_runtime::testing::kOutputElements4D];

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOp<float>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      anet_runtime::testing::kOutputShape4D, output_data,
      anet_runtime::testing::kGoldenDataSum4D, anet_runtime::Register_SUM(), &params);
}

TEST(ReduceTest, SumInt84DKeepDims) {
  int8_t expected_output_data_quant[anet_runtime::testing::kOutputElements4D];
  int8_t output_data_quant[anet_runtime::testing::kOutputElements4D];
  int8_t input_data_quant[anet_runtime::testing::kInputElements4D];

  float input_scale = 1.f;
  int input_zero_point = 0;
  float output_scale = 1.f;
  int output_zero_point = 0;

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      anet_runtime::testing::kOutputShape4D, anet_runtime::testing::kGoldenDataSum4D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_SUM(), &params, 1.0);
}

TEST(ReduceTest, SumInt164DKeepDims) {
  int16_t expected_output_data_quant[anet_runtime::testing::kOutputElements4D];
  int16_t output_data_quant[anet_runtime::testing::kOutputElements4D];
  int16_t input_data_quant[anet_runtime::testing::kInputElements4D];

  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  AnetRuntimeReducerParams params = {
      true  // keep_dims
  };

  anet_runtime::testing::TestReduceOpQuantized<int16_t>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      anet_runtime::testing::kOutputShape4D, anet_runtime::testing::kGoldenDataSum4D,
      output_data_quant, expected_output_data_quant, output_scale,
      output_zero_point, anet_runtime::Register_SUM(), &params, 1.0);
}

TEST(ReduceTest, SumFloat4DWithoutKeepDims) {
  int kOutputShape4D[] = {2, 2, 2};
  float output_data[anet_runtime::testing::kOutputElements4D];
  AnetRuntimeReducerParams params = {
      false  // keep_dims
  };

  anet_runtime::testing::TestReduceOp<float>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      kOutputShape4D, output_data, anet_runtime::testing::kGoldenDataSum4D,
      anet_runtime::Register_SUM(), &params);
}

TEST(ReduceTest, SumInt84DWithoutKeepDims) {
  int8_t expected_output_data_quant[anet_runtime::testing::kOutputElements4D];
  int8_t output_data_quant[anet_runtime::testing::kOutputElements4D];
  int8_t input_data_quant[anet_runtime::testing::kInputElements4D];

  int kOutputShape4D[] = {2, 2, 2};
  AnetRuntimeReducerParams params = {
      false  // keep_dims
  };
  float input_scale = 1.f;
  int input_zero_point = 0;
  float output_scale = 1.f;
  int output_zero_point = 0;

  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      kOutputShape4D, anet_runtime::testing::kGoldenDataSum4D, output_data_quant,
      expected_output_data_quant, output_scale, output_zero_point,
      anet_runtime::Register_SUM(), &params, 1.0);
}

TEST(ReduceTest, SumInt164DWithoutKeepDims) {
  int16_t expected_output_data_quant[anet_runtime::testing::kOutputElements4D];
  int16_t output_data_quant[anet_runtime::testing::kOutputElements4D];
  int16_t input_data_quant[anet_runtime::testing::kInputElements4D];

  int kOutputShape4D[] = {2, 2, 2};
  AnetRuntimeReducerParams params = {
      false  // keep_dims
  };
  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.5f;
  int output_zero_point = 0;

  anet_runtime::testing::TestReduceOpQuantized<int16_t>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      kOutputShape4D, anet_runtime::testing::kGoldenDataSum4D, output_data_quant,
      expected_output_data_quant, output_scale, output_zero_point,
      anet_runtime::Register_SUM(), &params, 1.0);
}

TEST(ReduceTest, SumInt164DWithoutKeepDimsDifferentScaleAndZeroPoint) {
  int16_t expected_output_data_quant[anet_runtime::testing::kOutputElements4D];
  int16_t output_data_quant[anet_runtime::testing::kOutputElements4D];
  int16_t input_data_quant[anet_runtime::testing::kInputElements4D];

  int kOutputShape4D[] = {2, 2, 2};
  AnetRuntimeReducerParams params = {
      false  // keep_dims
  };
  float input_scale = 0.5f;
  int input_zero_point = 0;
  float output_scale = 0.7f;
  int output_zero_point = 0;

  anet_runtime::testing::TestReduceOpQuantized<int16_t>(
      anet_runtime::testing::kInputShape4D, anet_runtime::testing::kInputData4D,
      input_data_quant, input_scale, input_zero_point,
      anet_runtime::testing::kAxisShape4D, anet_runtime::testing::kAxisData4D,
      kOutputShape4D, anet_runtime::testing::kGoldenDataSum4D, output_data_quant,
      expected_output_data_quant, output_scale, output_zero_point,
      anet_runtime::Register_SUM(), &params, 1.0);
}

TEST(ReduceTest, SumFloatSize1) {
  int input_shape[] = {1, 1};
  int output_shape[] = {1, 1};
  int axis_shape[] = {1, 1};
  int32_t axis_data[] = {0};
  float input_data[] = {1.0};
  float expected_output[] = {1.0};
  float actual_output_data[1];

  AnetRuntimeReducerParams params = {false};

  anet_runtime::testing::TestReduceOp<float>(
      input_shape, input_data, axis_shape, axis_data, output_shape,
      actual_output_data, expected_output, anet_runtime::Register_SUM(), &params);
}

TEST(ReduceTest, SumFloat2DRedundantDims) {
  int input_shape[] = {3, 1, 2, 4};
  int output_shape[] = {2, 1, 4};
  int axis_shape[] = {1, 1};
  int32_t axis_data[] = {1};
  float input_data[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
  float expected_output[] = {6.0, 8.0, 10.0, 12.0};
  float actual_output_data[4];

  AnetRuntimeReducerParams params = {false};

  anet_runtime::testing::TestReduceOp<float>(
      input_shape, input_data, axis_shape, axis_data, output_shape,
      actual_output_data, expected_output, anet_runtime::Register_SUM(), &params);
}

TEST(ReduceTest, SumFloatScalar) {
  int input_shape[] = {1, 1};
  int output_shape[] = {1, 1};
  int axis_shape[] = {1, 0};
  int32_t axis_data[] = {0};
  float input_data[] = {1.0};
  float expected_output[] = {1.0};
  float actual_output_data[1];

  AnetRuntimeReducerParams params = {false};

  anet_runtime::testing::TestReduceOp<float>(
      input_shape, input_data, axis_shape, axis_data, output_shape,
      actual_output_data, expected_output, anet_runtime::Register_SUM(), &params);
}

TEST(ReduceTest, AllOpTestNotKeepDims) {
  int input_shape[] = {3, 2, 3, 2};
  const bool input_data[] = {true, true, true, true, true, false,
                             true, true, true, true, true, true};
  int axis_shape[] = {1, 4};
  const int32_t axis_data[] = {1, 0, -3, -3};
  int output_shape[] = {1, 2};
  const bool expected_output_data[] = {true, false};
  bool output_data[2];

  AnetRuntimeReducerParams params = {false};

  anet_runtime::testing::TestReduceOp<bool>(
      input_shape, input_data, axis_shape, axis_data, output_shape, output_data,
      expected_output_data, anet_runtime::Register_REDUCE_ALL(), &params);
}

TEST(ReduceTest, AllOpTestKeepDims) {
  int input_shape[] = {3, 2, 3, 2};
  const bool input_data[] = {true, true, true, true, true, false,
                             true, true, true, true, true, true};
  int axis_shape[] = {1, 2};
  const int32_t axis_data[] = {0, 2};
  int output_shape[] = {1, 3};
  const bool expected_output_data[] = {true, true, false};
  bool output_data[3];

  AnetRuntimeReducerParams params = {true};

  anet_runtime::testing::TestReduceOp<bool>(
      input_shape, input_data, axis_shape, axis_data, output_shape, output_data,
      expected_output_data, anet_runtime::Register_REDUCE_ALL(), &params);
}

TEST(ReduceTest, MeanInt8NegativeAxesAndScalarOutput) {
  int input_shape[] = {3, 2, 2, 2};
  const float input_data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  // Negative and duplicate axes reducing all 3 dimensions to a 0D scalar.
  int axis_shape[] = {1, 4};
  const int32_t axis_data[] = {-1, 0, -2, -3};
  int scalar_output_shape[] = {0};
  const float expected_output_data[] = {4.5f};

  AnetRuntimeReducerParams params = {false};

  int8_t input_int8[8];
  int8_t output_int8[1];
  int8_t expected_int8[1];
  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      input_shape, input_data, input_int8, /*input_scale=*/0.25f,
      /*input_zero_point=*/-10, axis_shape, axis_data, scalar_output_shape,
      expected_output_data, output_int8, expected_int8, /*output_scale=*/0.5f,
      /*output_zero_point=*/5, anet_runtime::Register_MEAN(), &params, 1.0f);
}

TEST(ReduceTest, MeanInt16NegativeAxesAndScalarOutput) {
  int input_shape[] = {3, 2, 2, 2};
  const float input_data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  // Negative and duplicate axes reducing all 3 dimensions to a 0D scalar.
  int axis_shape[] = {1, 4};
  const int32_t axis_data[] = {-1, 0, -2, -3};
  int scalar_output_shape[] = {0};
  const float expected_output_data[] = {4.5f};

  AnetRuntimeReducerParams params = {false};

  int16_t input_int16[8];
  int16_t output_int16[1];
  int16_t expected_int16[1];
  anet_runtime::testing::TestReduceOpQuantized<int16_t>(
      input_shape, input_data, input_int16, /*input_scale=*/0.25f,
      /*input_zero_point=*/-10, axis_shape, axis_data, scalar_output_shape,
      expected_output_data, output_int16, expected_int16, /*output_scale=*/0.5f,
      /*output_zero_point=*/5, anet_runtime::Register_MEAN(), &params, 1.0f);
}

TEST(ReduceTest, Int8MaxNegativeAndDuplicateAxes) {
  int input_shape[] = {3, 2, 3, 2};
  const float input_data[] = {-5.0f, 1.0f, 3.0f, -2.0f, 7.0f,  4.0f,
                              0.0f,  8.0f, 2.0f, 6.0f,  -1.0f, 5.0f};
  int axis_shape[] = {1, 4};
  const int32_t axis_data[] = {1, 0, -3, -3};
  int output_shape[] = {1, 2};
  const float expected_output_data[] = {7.0f, 8.0f};

  AnetRuntimeReducerParams params = {false};
  int8_t input_quant[12];
  int8_t output_quant[2];
  int8_t expected_quant[2];
  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      input_shape, input_data, input_quant, /*input_scale=*/0.25f,
      /*input_zero_point=*/-8, axis_shape, axis_data, output_shape,
      expected_output_data, output_quant, expected_quant,
      /*output_scale=*/0.25f, /*output_zero_point=*/-8,
      anet_runtime::Register_REDUCE_MAX(), &params);
}

TEST(ReduceTest, Int8MaxScalarOutput) {
  int input_shape[] = {3, 2, 3, 2};
  const float input_data[] = {-5.0f, 1.0f, 3.0f, -2.0f, 7.0f,  4.0f,
                              0.0f,  8.0f, 2.0f, 6.0f,  -1.0f, 5.0f};
  int all_axis_shape[] = {1, 3};
  const int32_t all_axis_data[] = {-1, -2, -3};
  int scalar_output_shape[] = {0};
  const float expected_scalar_data[] = {8.0f};

  AnetRuntimeReducerParams params = {false};
  int8_t input_quant[12];
  int8_t scalar_output_quant[1];
  int8_t expected_scalar_quant[1];
  anet_runtime::testing::TestReduceOpQuantized<int8_t>(
      input_shape, input_data, input_quant, /*input_scale=*/0.25f,
      /*input_zero_point=*/-8, all_axis_shape, all_axis_data,
      scalar_output_shape, expected_scalar_data, scalar_output_quant,
      expected_scalar_quant, /*output_scale=*/0.25f, /*output_zero_point=*/-8,
      anet_runtime::Register_REDUCE_MAX(), &params);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
