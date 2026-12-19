#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

// Shapes and values for mixed broadcast tests.
constexpr int kBroadcastOutputDimsCount = 36;
constexpr int kBroadcastNumShapes = 4;

int broadcast_input1_shape[] = {4, 2, 3, 1, 2};
const float broadcast_input1_values[] = {-0.3, 2.3, 0.9,  0.5, 0.8, -1.1,
                                         1.2,  2.8, -1.6, 0.0, 0.7, -2.2};
const float broadcast_input2_values[] = {0.2, 0.3, -0.4, 0.5, 1.0, 0.9};
// clang-format off
const float
    broadcast_goldens[kBroadcastNumShapes][kBroadcastOutputDimsCount] = {
        {-0.1, 2.6,  -0.7, 2.8,  0.7,  3.2,  1.1, 0.8,  0.5, 1.0,  1.9, 1.4,
         1.0,  -0.8, 0.4,  -0.6, 1.8,  -0.2, 1.4, 3.1,  0.8, 3.3,  2.2, 3.7,
         -1.4, 0.3,  -2.0, 0.5,  -0.6, 0.9,  0.9, -1.9, 0.3, -1.7, 1.7, -1.3},
        {-0.1, 2.6, 0.5, 1.0, 1.8, -0.2, 1.4, 3.1, -2.0, 0.5, 1.7, -1.3},
        {-0.1, 2.5,  0.0,  2.6,  -0.7, 1.9,  1.1, 0.7,  1.2, 0.8,  0.5, 0.1,
         1.0,  -0.9, 1.1,  -0.8, 0.4,  -1.5, 1.7, 3.3,  2.2, 3.8,  2.1, 3.7,
         -1.1, 0.5,  -0.6, 1.0,  -0.7, 0.9,  1.2, -1.7, 1.7, -1.2, 1.6, -1.3},
        {-0.1, 2.5, 1.2, 0.8, 0.4, -1.5, 1.7, 3.3, -0.6, 1.0, 1.6, -1.3},
};
// clang-format on

constexpr int kBroadcastMaxShapeSize = 5;
int broadcast_input2_shapes[kBroadcastNumShapes][kBroadcastMaxShapeSize] = {
    {4, 1, 1, 3, 2},
    {4, 1, 3, 1, 2},
    {4, 2, 1, 3, 1},
    {4, 2, 3, 1, 1},
};
int broadcast_output_shapes[kBroadcastNumShapes][kBroadcastMaxShapeSize] = {
    {4, 2, 3, 3, 2},
    {4, 2, 3, 1, 2},
    {4, 2, 3, 3, 2},
    {4, 2, 3, 1, 2},
};

template <typename T>
void ValidateAddGoldens(AnetRuntimeTensor* tensors, int tensors_size,
                        const T* golden, T* output, int output_size,
                        AnetRuntimeFusedActivation activation,
                        float tolerance = 1e-5) {
  AnetRuntimeAddParams builtin_data;
  builtin_data.activation = activation;

  int inputs_array_data[] = {2, 0, 1};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 2};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = Register_ADD();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, &builtin_data);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_size; ++i) {
    EXPECT_NEAR(golden[i], output[i], tolerance);
  }
}

void TestAddFloat(int* input1_dims_data, const float* input1_data,
                  int* input2_dims_data, const float* input2_data,
                  int* output_dims_data, const float* expected_output,
                  AnetRuntimeFusedActivation activation, float* output_data) {
  AnetRuntimeIntArray* input1_dims = IntArrayFromInts(input1_dims_data);
  AnetRuntimeIntArray* input2_dims = IntArrayFromInts(input2_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  constexpr int inputs_size = 2;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input1_data, input1_dims),
      CreateTensor(input2_data, input2_dims),
      CreateTensor(output_data, output_dims),
  };

  ValidateAddGoldens(tensors, tensors_size, expected_output, output_data,
                     ElementCount(*output_dims), activation);
}

void TestAddInt32(int* input1_dims_data, const int32_t* input1_data,
                  int* input2_dims_data, const int32_t* input2_data,
                  int* output_dims_data, const int32_t* expected_output,
                  AnetRuntimeFusedActivation activation, int32_t* output_data) {
  AnetRuntimeIntArray* input1_dims = IntArrayFromInts(input1_dims_data);
  AnetRuntimeIntArray* input2_dims = IntArrayFromInts(input2_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  constexpr int inputs_size = 2;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input1_data, input1_dims),
      CreateTensor(input2_data, input2_dims),
      CreateTensor(output_data, output_dims),
  };
  ValidateAddGoldens(tensors, tensors_size, expected_output, output_data,
                     ElementCount(*output_dims), activation);
}

template <typename T>
void TestAddQuantized(int* input1_dims_data, const float* input1_data,
                      T* input1_quantized, float input1_scale,
                      int input1_zero_point, int* input2_dims_data,
                      const float* input2_data, T* input2_quantized,
                      float input2_scale, int input2_zero_point,
                      int* output_dims_data, const float* golden,
                      T* golden_quantized, float output_scale,
                      int output_zero_point, AnetRuntimeFusedActivation activation,
                      T* output_data) {
  AnetRuntimeIntArray* input1_dims = IntArrayFromInts(input1_dims_data);
  AnetRuntimeIntArray* input2_dims = IntArrayFromInts(input2_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  constexpr int inputs_size = 2;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      anet_runtime::testing::CreateQuantizedTensor(input1_data, input1_quantized,
                                             input1_dims, input1_scale,
                                             input1_zero_point),
      anet_runtime::testing::CreateQuantizedTensor(input2_data, input2_quantized,
                                             input2_dims, input2_scale,
                                             input2_zero_point),
      anet_runtime::testing::CreateQuantizedTensor(output_data, output_dims,
                                             output_scale, output_zero_point),
  };
  anet_runtime::Quantize(golden, golden_quantized, ElementCount(*output_dims),
                   output_scale, output_zero_point);

  ValidateAddGoldens(tensors, tensors_size, golden_quantized, output_data,
                     ElementCount(*output_dims), activation);
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(AddTest, FloatAddNoActivation) {
  int inout_shape[] = {4, 1, 2, 2, 1};
  const float input1_values[] = {-2.0, 0.2, 0.7, 0.8};
  const float input2_values[] = {0.1, 0.2, 0.3, 0.5};
  const float golden_values[] = {-1.9, 0.4, 1.0, 1.3};
  constexpr int kOutputDimsCount = 4;
  float output_data[kOutputDimsCount];
  anet_runtime::testing::TestAddFloat(inout_shape, input1_values, inout_shape,
                                input2_values, inout_shape, golden_values,
                                kAnetRuntimeActNone, output_data);
}

TEST(AddTest, FloatAddActivationRelu1) {
  int inout_shape[] = {4, 1, 2, 2, 1};
  const float input1_values[] = {-2.0, 0.2, 0.7, 0.8};
  const float input2_values[] = {0.1, 0.2, 0.3, 0.5};
  const float golden_values[] = {-1.0, 0.4, 1.0, 1.0};

  constexpr int kOutputDimsCount = 4;
  float output_data[kOutputDimsCount];
  anet_runtime::testing::TestAddFloat(inout_shape, input1_values, inout_shape,
                                input2_values, inout_shape, golden_values,
                                kAnetRuntimeActReluN1To1, output_data);
}

TEST(AddTest, FloatAddVariousInputShapes) {
  constexpr int kOutputDimsCount = 6;
  float output_data[kOutputDimsCount];

  const float input1_values[] = {-2.0, 0.2, 0.7, 0.8, 1.1, 2.0};
  const float input2_values[] = {0.1, 0.2, 0.3, 0.5, 1.1, 0.1};
  const float expected_output[] = {-1.9, 0.4, 1.0, 1.3, 2.2, 2.1};

  constexpr int num_shapes = 4;
  constexpr int max_shape_size = 5;
  int test_shapes[num_shapes][max_shape_size] = {
      {1, 6},
      {2, 2, 3},
      {3, 2, 1, 3},
      {4, 1, 3, 1, 2},
  };

  for (int i = 0; i < num_shapes; ++i) {
    anet_runtime::testing::TestAddFloat(test_shapes[i], input1_values, test_shapes[i],
                                  input2_values, test_shapes[i],
                                  expected_output, kAnetRuntimeActNone, output_data);
  }
}

TEST(AddTest, FloatAddWithScalarBroadcast) {
  constexpr int kOutputDimsCount = 6;
  float output_data[kOutputDimsCount];

  const float input1_values[] = {-2.0, 0.2, 0.7, 0.8, 1.1, 2.0};
  int input2_shape[] = {0};
  const float input2_values[] = {0.1};
  const float expected_output[] = {-1.9, 0.3, 0.8, 0.9, 1.2, 2.1};

  constexpr int num_shapes = 4;
  constexpr int max_shape_size = 5;
  int test_shapes[num_shapes][max_shape_size] = {
      {1, 6},
      {2, 2, 3},
      {3, 2, 1, 3},
      {4, 1, 3, 1, 2},
  };

  for (int i = 0; i < num_shapes; ++i) {
    anet_runtime::testing::TestAddFloat(test_shapes[i], input1_values, input2_shape,
                                  input2_values, test_shapes[i],
                                  expected_output, kAnetRuntimeActNone, output_data);
  }
}

TEST(AddTest, Int32AddNoActivation) {
  int inout_shape[] = {4, 1, 2, 2, 1};
  const int32_t input1_values[] = {-2, 2147483646, -1, 1146622854};
  const int32_t input2_values[] = {3, 1, -2147483647, -726978367};
  const int32_t golden_values[] = {1, 2147483647, -2147483648, 419644487};
  constexpr int kOutputDimsCount = 4;
  int32_t output_data[kOutputDimsCount];
  anet_runtime::testing::TestAddInt32(inout_shape, input1_values, inout_shape,
                                input2_values, inout_shape, golden_values,
                                kAnetRuntimeActNone, output_data);
}

TEST(AddTest, QuantizedAddNoActivationInt8) {
  const float scales[] = {0.25, 0.5, 1.0};
  const int zero_points[] = {-10, 4, 13};
  int inout_shape[] = {4, 1, 2, 2, 1};
  const float input1_values[] = {-2.01, -1.01, -0.01, 0.98};
  const float input2_values[] = {1.01, 1.99, 2.99, 4.02};
  const float golden_values[] = {-1, 1, 3, 5};

  constexpr int kOutputDimsCount = 4;
  int8_t input1_quantized[kOutputDimsCount];
  int8_t input2_quantized[kOutputDimsCount];
  int8_t golden_quantized[kOutputDimsCount];
  int8_t output[kOutputDimsCount];

  anet_runtime::testing::TestAddQuantized(
      inout_shape, input1_values, input1_quantized, scales[0], zero_points[0],
      inout_shape, input2_values, input2_quantized, scales[1], zero_points[1],
      inout_shape, golden_values, golden_quantized, scales[2], zero_points[2],
      kAnetRuntimeActNone, output);
}

TEST(AddTest, QuantizedAddActivationRelu1Int8) {
  const float scales[] = {0.25, 0.5, 1.0};
  const int zero_points[] = {-10, 4, 13};
  int inout_shape[] = {4, 1, 2, 2, 1};
  const float input1_values[] = {-2.01, -1.01, -0.01, 0.98};
  const float input2_values[] = {1.01, 1.99, 2.99, 4.02};
  const float golden_values[] = {-1, 1, 1, 1};

  constexpr int kOutputDimsCount = 4;
  int8_t input1_quantized[kOutputDimsCount];
  int8_t input2_quantized[kOutputDimsCount];
  int8_t golden_quantized[kOutputDimsCount];
  int8_t output[kOutputDimsCount];

  anet_runtime::testing::TestAddQuantized(
      inout_shape, input1_values, input1_quantized, scales[0], zero_points[0],
      inout_shape, input2_values, input2_quantized, scales[1], zero_points[1],
      inout_shape, golden_values, golden_quantized, scales[2], zero_points[2],
      kAnetRuntimeActReluN1To1, output);
}

TEST(AddTest, QuantizedAddVariousInputShapesInt8) {
  const float scales[] = {0.1, 0.05, 0.1};
  const int zero_points[] = {-9, 5, 14};

  constexpr int num_shapes = 4;
  constexpr int max_shape_size = 5;
  int test_shapes[num_shapes][max_shape_size] = {
      {1, 6},
      {2, 2, 3},
      {3, 2, 1, 3},
      {4, 1, 3, 1, 2},
  };

  const float input1_values[] = {-2.0, 0.2, 0.7, 0.8, 1.1, 2.0};
  const float input2_values[] = {0.1, 0.2, 0.3, 0.5, 1.1, 0.1};
  const float golden_values[] = {-1.9, 0.4, 1.0, 1.3, 2.2, 2.1};

  constexpr int kOutputDimsCount = 6;
  int8_t input1_quantized[kOutputDimsCount];
  int8_t input2_quantized[kOutputDimsCount];
  int8_t golden_quantized[kOutputDimsCount];
  int8_t output[kOutputDimsCount];

  for (int i = 0; i < num_shapes; i++) {
    anet_runtime::testing::TestAddQuantized(
        test_shapes[i], input1_values, input1_quantized, scales[0],
        zero_points[0], test_shapes[i], input2_values, input2_quantized,
        scales[1], zero_points[1], test_shapes[i], golden_values,
        golden_quantized, scales[2], zero_points[2], kAnetRuntimeActNone, output);
  }
}

TEST(AddTest, QuantizedAddWithScalarBroadcastFloat) {
  float output_float[anet_runtime::testing::kBroadcastOutputDimsCount];

  for (int i = 0; i < anet_runtime::testing::kBroadcastNumShapes; ++i) {
    anet_runtime::testing::TestAddFloat(anet_runtime::testing::broadcast_input1_shape,
                                  anet_runtime::testing::broadcast_input1_values,
                                  anet_runtime::testing::broadcast_input2_shapes[i],
                                  anet_runtime::testing::broadcast_input2_values,
                                  anet_runtime::testing::broadcast_output_shapes[i],
                                  anet_runtime::testing::broadcast_goldens[i],
                                  kAnetRuntimeActNone, output_float);
  }
}

TEST(AddTest, QuantizedAddWithScalarBroadcastInt8) {
  const float input1_values[] = {-2.0, 0.2, 0.7, 0.8, 1.1, 2.0};
  int input2_shape[] = {0};
  const float input2_values[] = {0.1};
  const float golden[] = {-1.9, 0.3, 0.8, 0.9, 1.2, 2.1};

  constexpr int num_shapes = 4;
  constexpr int max_shape_size = 5;
  int test_shapes[num_shapes][max_shape_size] = {
      {1, 6},
      {2, 2, 3},
      {3, 2, 1, 3},
      {4, 1, 3, 1, 2},
  };

  const float scales[] = {0.1, 0.05, 0.05};
  const int zero_points[] = {-8, 4, 12};

  constexpr int kOutputDimsCount = 6;
  int8_t input1_quantized[kOutputDimsCount];
  int8_t input2_quantized[kOutputDimsCount];
  int8_t golden_quantized[kOutputDimsCount];
  int8_t output[kOutputDimsCount];

  for (int i = 0; i < num_shapes; ++i) {
    anet_runtime::testing::TestAddQuantized(
        test_shapes[i], input1_values, input1_quantized, scales[0],
        zero_points[0], input2_shape, input2_values, input2_quantized,
        scales[1], zero_points[1], test_shapes[i], golden, golden_quantized,
        scales[2], zero_points[2], kAnetRuntimeActNone, output);
  }
}

TEST(AddTest, QuantizedAddWithMixedBroadcastInt8) {
  const float scales[] = {0.1, 0.05, 0.1};
  const int zero_points[] = {-10, -5, 7};
  int8_t input1_quantized[anet_runtime::testing::kBroadcastOutputDimsCount];
  int8_t input2_quantized[anet_runtime::testing::kBroadcastOutputDimsCount];
  int8_t golden_quantized[anet_runtime::testing::kBroadcastOutputDimsCount];
  int8_t output[anet_runtime::testing::kBroadcastOutputDimsCount];

  for (int i = 0; i < anet_runtime::testing::kBroadcastNumShapes; ++i) {
    anet_runtime::testing::TestAddQuantized(
        anet_runtime::testing::broadcast_input1_shape,
        anet_runtime::testing::broadcast_input1_values, input1_quantized, scales[0],
        zero_points[0], anet_runtime::testing::broadcast_input2_shapes[i],
        anet_runtime::testing::broadcast_input2_values, input2_quantized, scales[1],
        zero_points[1], anet_runtime::testing::broadcast_output_shapes[i],
        anet_runtime::testing::broadcast_goldens[i], golden_quantized, scales[2],
        zero_points[2], kAnetRuntimeActNone, output);
  }
}

TEST(AddTest, QuantizedAddNoActivationInt16) {
  const float scales[] = {0.25, 0.5, 1.0};
  const int zero_points[] = {0, 0, 0};
  int inout_shape[] = {4, 1, 2, 2, 1};
  const float input1_values[] = {-2.01, -1.01, -0.01, 0.98};
  const float input2_values[] = {1.01, 2.01, 3.01, 4.02};
  const float golden_values[] = {-1, 1, 3, 5};

  constexpr int kOutputDimsCount = 4;
  int16_t input1_quantized[kOutputDimsCount];
  int16_t input2_quantized[kOutputDimsCount];
  int16_t golden_quantized[kOutputDimsCount];
  int16_t output[kOutputDimsCount];

  anet_runtime::testing::TestAddQuantized(
      inout_shape, input1_values, input1_quantized, scales[0], zero_points[0],
      inout_shape, input2_values, input2_quantized, scales[1], zero_points[1],
      inout_shape, golden_values, golden_quantized, scales[2], zero_points[2],
      kAnetRuntimeActNone, output);
}

TEST(AddTest, QuantizedAddActivationRelu1Int16) {
  const float scales[] = {0.25, 0.5, 1.0};
  const int zero_points[] = {0, 0, 0};
  int inout_shape[] = {4, 1, 2, 2, 1};
  const float input1_values[] = {-2.01, -1.01, -0.01, 0.98};
  const float input2_values[] = {1.01, 1.99, 2.99, 4.02};
  const float golden_values[] = {-1, 1, 1, 1};

  constexpr int kOutputDimsCount = 4;
  int16_t input1_quantized[kOutputDimsCount];
  int16_t input2_quantized[kOutputDimsCount];
  int16_t golden_quantized[kOutputDimsCount];
  int16_t output[kOutputDimsCount];

  anet_runtime::testing::TestAddQuantized(
      inout_shape, input1_values, input1_quantized, scales[0], zero_points[0],
      inout_shape, input2_values, input2_quantized, scales[1], zero_points[1],
      inout_shape, golden_values, golden_quantized, scales[2], zero_points[2],
      kAnetRuntimeActReluN1To1, output);
}

TEST(AddTest, QuantizedAddVariousInputShapesInt16) {
  const float scales[] = {0.1, 0.05, 0.1};
  const int zero_points[] = {0, 0, 0};

  constexpr int num_shapes = 4;
  constexpr int max_shape_size = 5;
  int test_shapes[num_shapes][max_shape_size] = {
      {1, 6},
      {2, 2, 3},
      {3, 2, 1, 3},
      {4, 1, 3, 1, 2},
  };

  const float input1_values[] = {-2.0, 0.2, 0.7, 0.8, 1.1, 2.0};
  const float input2_values[] = {0.1, 0.2, 0.3, 0.5, 1.1, 0.1};
  const float golden_values[] = {-1.9, 0.4, 1.0, 1.3, 2.2, 2.1};

  constexpr int kOutputDimsCount = 6;
  int16_t input1_quantized[kOutputDimsCount];
  int16_t input2_quantized[kOutputDimsCount];
  int16_t golden_quantized[kOutputDimsCount];
  int16_t output[kOutputDimsCount];

  for (int i = 0; i < num_shapes; i++) {
    anet_runtime::testing::TestAddQuantized(
        test_shapes[i], input1_values, input1_quantized, scales[0],
        zero_points[0], test_shapes[i], input2_values, input2_quantized,
        scales[1], zero_points[1], test_shapes[i], golden_values,
        golden_quantized, scales[2], zero_points[2], kAnetRuntimeActNone, output);
  }
}

TEST(AddTest, QuantizedAddWithScalarBroadcastInt16) {
  const float input1_values[] = {-2.0, 0.2, 0.7, 0.8, 1.1, 2.0};
  int input2_shape[] = {0};
  const float input2_values[] = {0.1};
  const float golden[] = {-1.9, 0.3, 0.8, 0.9, 1.2, 2.1};

  constexpr int num_shapes = 4;
  constexpr int max_shape_size = 5;
  int test_shapes[num_shapes][max_shape_size] = {
      {1, 6},
      {2, 2, 3},
      {3, 2, 1, 3},
      {4, 1, 3, 1, 2},
  };

  const float scales[] = {0.1, 0.05, 0.05};
  const int zero_points[] = {0, 0, 0};

  constexpr int kOutputDimsCount = 6;
  int16_t input1_quantized[kOutputDimsCount];
  int16_t input2_quantized[kOutputDimsCount];
  int16_t golden_quantized[kOutputDimsCount];
  int16_t output[kOutputDimsCount];

  for (int i = 0; i < num_shapes; ++i) {
    anet_runtime::testing::TestAddQuantized(
        test_shapes[i], input1_values, input1_quantized, scales[0],
        zero_points[0], input2_shape, input2_values, input2_quantized,
        scales[1], zero_points[1], test_shapes[i], golden, golden_quantized,
        scales[2], zero_points[2], kAnetRuntimeActNone, output);
  }
}

TEST(AddTest, QuantizedAddWithMixedBroadcastInt16) {
  const float scales[] = {0.1, 0.05, 0.1};
  const int zero_points[] = {0, 0, 0};
  int16_t input1_quantized[anet_runtime::testing::kBroadcastOutputDimsCount];
  int16_t input2_quantized[anet_runtime::testing::kBroadcastOutputDimsCount];
  int16_t golden_quantized[anet_runtime::testing::kBroadcastOutputDimsCount];
  int16_t output[anet_runtime::testing::kBroadcastOutputDimsCount];

  for (int i = 0; i < anet_runtime::testing::kBroadcastNumShapes; ++i) {
    anet_runtime::testing::TestAddQuantized(
        anet_runtime::testing::broadcast_input1_shape,
        anet_runtime::testing::broadcast_input1_values, input1_quantized, scales[0],
        zero_points[0], anet_runtime::testing::broadcast_input2_shapes[i],
        anet_runtime::testing::broadcast_input2_values, input2_quantized, scales[1],
        zero_points[1], anet_runtime::testing::broadcast_output_shapes[i],
        anet_runtime::testing::broadcast_goldens[i], golden_quantized, scales[2],
        zero_points[2], kAnetRuntimeActNone, output);
  }
}

ANET_RUNTIME_MICRO_TESTS_MAIN
