#include "anet_runtime/micro/kernels/transpose_conv.h"

#include <type_traits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

using micro::kTransposeConvBiasTensor;
using micro::kTransposeConvFilterTensor;
using micro::kTransposeConvInputTensor;
using micro::kTransposeConvOutputTensor;
using micro::kTransposeConvQuantizedDimension;

// Common inputs and outputs.
constexpr int kInputElements = 32;
static int kInputShape[] = {4, 1, 4, 4, 2};
static const float kInputData[kInputElements] = {
    1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};

constexpr int kFilterElements = 18;
static int kFilterShape[] = {4, 1, 3, 3, 2};
static const float kFilterData[kFilterElements] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};

constexpr int kBiasElements = 1;
static int kBiasShape[] = {4, 1, 1, 1, 1};
static const float kBiasData[kBiasElements] = {0};

constexpr int kOutputElements = 16;
static int kOutputShape[] = {4, 1, 4, 4, 1};
static const float kGoldenData[kOutputElements] = {
    184,  412,  568,  528,  678,  1347, 1689, 1434,
    1494, 2715, 3057, 2442, 1968, 3352, 3652, 2760};

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

constexpr size_t kTransposeConvMaxTensors = 5;
constexpr size_t kTransposeConvMaxInputTensors = 4;

// compressed filter data for kBinQuant scheme, matches kFilterData
// Align the tensor data the same as a Buffer in the schema
alignas(16) constexpr uint8_t kBinQuantFilterData[] = {
    0x00, 0x44, 0x32, 0x14, 0xC7, 0x42, 0x54, 0xB6, 0x35, 0xCF, 0x84, 0x40};
constexpr int kBinQuantFilterBitWidth = 5;
// compressed bias data for kBinQuant scheme, matches kBiasData
// Align the tensor data the same as a Buffer in the schema
alignas(16) constexpr uint8_t kBinQuantBiasData[] = {0x00};
constexpr int kBinQuantBiasBitWidth = 1;

// Common inputs and outputs (quantized single channel).
// data from AnetRuntime test: SimpleBiasTestQuantizedPerChannelSingleChannel
static int kInputShapeQ1[] = {4, 1, 4, 4, 1};
static constexpr float kInputDataQ1[] = {1, 2,  3,  4,  5,  6,  7,  8,
                                         9, 10, 11, 12, 13, 14, 15, 16};
constexpr size_t kInputElementsQ1 = std::extent<decltype(kInputDataQ1)>::value;

constexpr int kNumChannelsQ1 = 1;
static int kFilterShapeQ1[] = {4, 1, 3, 3, 1};
static constexpr float kFilterDataQ1[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
constexpr size_t kFilterElementsQ1 =
    std::extent<decltype(kFilterDataQ1)>::value;

static int kBiasShapeQ1[] = {1, 1};
static constexpr float kBiasDataQ1[] = {1};
constexpr size_t kBiasElementsQ1 = std::extent<decltype(kBiasDataQ1)>::value;

static int kOutputShapeQ1[] = {4, 1, 4, 4, 1};
static constexpr float kGoldenDataQ1[] = {
    30, 62, 84, 76, 100, 194, 238, 200, 208, 372, 418, 330, 264, 446, 486, 366};
constexpr int kOutputElementsQ1 = std::extent<decltype(kGoldenDataQ1)>::value;

// compressed filter data for kBinQuant scheme, matches kFilterDataQ1
// Align the tensor data the same as a Buffer in the schema
alignas(16) constexpr uint8_t kBinQuantFilterDataQ1[] = {0x01, 0x23, 0x45, 0x67,
                                                         0x80};
constexpr int kBinQuantFilterBitWidthQ1 = 4;
// compressed bias data for kBinQuant scheme, matches kBiasDataQ1
// Align the tensor data the same as a Buffer in the schema
alignas(16) constexpr uint8_t kBinQuantBiasDataQ1[] = {0x00};
constexpr int kBinQuantBiasBitWidthQ1 = 1;

// Common inputs and outputs (quantized multi channel).
// data from AnetRuntime test: SimpleBiasTestQuantizedPerChannel16x8Bias64
static int kInputShapeQ2[] = {4, 1, 2, 3, 2};
static constexpr float kInputDataQ2[] = {
    // [1 * 2 * 3 * 2] as [batch, y, x, input_channel]
    3,  2,   // batch = 0, y = 0, x = 0
    1,  -1,  // batch = 0, y = 0, x = 1
    -2, -3,  // batch = 0, y = 0, x = 2
    4,  3,   // batch = 0, y = 1, x = 0
    2,  -2,  // batch = 0, y = 1, x = 1
    -3, -4,  // batch = 0, y = 1, x = 2
};
constexpr size_t kInputElementsQ2 = std::extent<decltype(kInputDataQ2)>::value;

constexpr int kNumChannelsQ2 = 2;
static int kFilterShapeQ2[] = {4, 2, 2, 2, 2};
// Original filter data:
// static constexpr float kFilterDataQ2[] = {
//     // [2 * 2 * 2 * 2] as [output_channel, y, x, input_channel]
//     1, 2,  // out channel = 0, y = 0, x = 0
//     3, 4,  // out channel = 0, y = 0, x = 1
//     3, 4,  // out channel = 0, y = 1, x = 0
//     5, 6,  // out channel = 0, y = 1, x = 1
//     7, 8,  // out channel = 1, y = 0, x = 0
//     5, 6,  // out channel = 1, y = 0, x = 1
//     3, 4,  // out channel = 1, y = 1, x = 0
//     1, 2,  // out channel = 1, y = 1, x = 1
// };

static int kBiasShapeQ2[] = {1, 2};
static constexpr float kBiasDataQ2[] = {3, -2};
constexpr size_t kBiasElementsQ2 = std::extent<decltype(kBiasDataQ2)>::value;

static int kOutputShapeQ2[] = {4, 1, 2, 3, 2};
static constexpr float kGoldenDataQ2[] = {10, 35, 19, 24, -6,  -41,
                                          30, 64, 51, 40, -29, -64};
constexpr int kOutputElementsQ2 = std::extent<decltype(kGoldenDataQ2)>::value;

// compressed filter data for kBinQuant scheme, matches kFilterDataQ2
// Align the tensor data the same as a Buffer in the schema
alignas(16) constexpr uint8_t kBinQuantFilterDataQ2[] = {0x05, 0x34, 0xE5,
                                                         0xDE, 0x54, 0xC1};
constexpr float kBinQuantFilterValueTableQ2[] = {1, 2, 3, 4, 5, 6, 0, 0,
                                                 1, 2, 3, 4, 5, 6, 7, 8};
constexpr size_t kBinQuantFilterValueTableElementsQ2 =
    std::extent<decltype(kBinQuantFilterValueTableQ2)>::value;
constexpr int kBinQuantFilterBitWidthQ2 = 3;
// compressed bias data for kBinQuant scheme, matches kBiasDataQ2
// Align the tensor data the same as a Buffer in the schema
alignas(16) constexpr uint8_t kBinQuantBiasDataQ2[] = {0x00};
constexpr int kBinQuantBiasBitWidthQ2 = 1;

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

// Transpose conv uses AnetRuntimeConvParams.
static const AnetRuntimeConvParams common_conv_params = {
    kAnetRuntimePaddingSame,  // padding
    1,                   // stride_width
    1,                   // stride_height
    kAnetRuntimeActNone,
    1,
    1,
    kAnetRuntimeNoType};

template <typename T>
AnetRuntimeStatus InvokeTransposeConv(
    AnetRuntimeTensor* tensors, int tensors_size, int output_length,
    const AnetRuntimeConvParams* conv_params, T* output_data
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    ,
    const CompressedTensorList* comp_list_p = nullptr
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
) {
  // TODO(b/358151309): support optional bias tensor
  int inputs_array_data[] = {4, 0, 1, 2, 3};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 4};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_TRANSPOSE_CONV();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, conv_params
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
                             ,
                             nullptr, comp_list_p
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
  );

  const char* init_data = reinterpret_cast<const char*>(conv_params);
  AnetRuntimeStatus status = runner.InitAndPrepare(init_data);
  if (status != kAnetRuntimeOk) {
    return status;
  }
  return runner.Invoke();
}

template <typename T, typename TF = void, typename TB = void>
void ValidateTransposeConvGoldens(
    AnetRuntimeTensor* tensors, int tensors_size, const T* expected_output_data,
    int output_length, const AnetRuntimeConvParams* conv_params, T* output_data,
    float tolerance = 1e-5f
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    ,
    const TestCompressionInfo<TF>* filter_comp_info = nullptr,
    const TestCompressionInfo<TB>* bias_comp_info = nullptr
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
) {
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  TestCompressedList<kTransposeConvMaxInputTensors> tcl;
  if (filter_comp_info != nullptr) {
    ASSERT_EQ(
        tcl.AddInput(*filter_comp_info, tensors[kTransposeConvFilterTensor],
                     kTransposeConvFilterTensor),
        kAnetRuntimeOk);
  }
  if (bias_comp_info != nullptr) {
    ASSERT_EQ(tcl.AddInput(*bias_comp_info, tensors[kTransposeConvBiasTensor],
                           kTransposeConvBiasTensor),
              kAnetRuntimeOk);
  }
  const CompressedTensorList* comp_list_p = tcl.GetCompressedTensorList();

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  AnetRuntimeStatus status = InvokeTransposeConv(
      tensors, tensors_size, output_length, conv_params, output_data
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
      ,
      comp_list_p
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
  );
  ASSERT_EQ(status, kAnetRuntimeOk);
  for (int i = 0; i < output_length; ++i) {
    EXPECT_NEAR(expected_output_data[i], output_data[i], tolerance);
  }
}

void TestTransposeConvFloat(
    int* input_dims_data, const float* input_data, int* filter_dims_data,
    const float* filter_data, int* bias_dims_data, const float* bias_data,
    int* output_dims_data, const float* expected_output_data,
    const AnetRuntimeConvParams* conv_params, float* output_data
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    ,
    const TestCompressionInfo<const float>* filter_comp_info = nullptr,
    const TestCompressionInfo<const float>* bias_comp_info = nullptr
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* filter_dims = IntArrayFromInts(filter_dims_data);
  AnetRuntimeIntArray* bias_dims = IntArrayFromInts(bias_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  int output_shape_dims_data[] = {1, 0};
  int32_t* output_shape = nullptr;
  AnetRuntimeIntArray* output_shape_dims = IntArrayFromInts(output_shape_dims_data);

  constexpr int inputs_size = 4;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(output_shape, output_shape_dims),
      CreateTensor(filter_data, filter_dims),
      CreateTensor(input_data, input_dims),
      CreateTensor(bias_data, bias_dims),
      CreateTensor(output_data, output_dims),
  };

  ValidateTransposeConvGoldens(tensors, tensors_size, expected_output_data,
                               output_dims_count, conv_params, output_data
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
                               ,
                               1e-5, filter_comp_info, bias_comp_info
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
  );
}

void TestTransposeConvQuantized(
    int* input_dims_data, const float* input_data, int8_t* input_quantized,
    float input_scale, int input_zero_point, int* filter_dims_data,
    const float* filter_data, int8_t* filter_quantized, float filter_scale,
    int* bias_dims_data, const float* bias_data, int32_t* bias_quantized,
    float* bias_scales, int* bias_zero_points, int* output_dims_data,
    const float* expected_output_data, int8_t* expected_output_quantized,
    float output_scale, int output_zero_point,
    const AnetRuntimeConvParams* conv_params, int8_t* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* filter_dims = IntArrayFromInts(filter_dims_data);
  AnetRuntimeIntArray* bias_dims = IntArrayFromInts(bias_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  int filter_zero_points[5];
  float filter_scales[5];
  AnetRuntimeAffineQuantization filter_quant;
  AnetRuntimeTensor filter_tensor = CreateSymmetricPerChannelQuantizedTensor(
      filter_data, filter_quantized, filter_dims, filter_scales,
      filter_zero_points, &filter_quant, 0 /* quantized dimension */);
  anet_runtime::Quantize(expected_output_data, expected_output_quantized,
                   output_dims_count, output_scale, 0);

  int output_shape_dims_data[] = {1, 0};
  int32_t* output_shape = nullptr;
  AnetRuntimeIntArray* output_shape_dims = IntArrayFromInts(output_shape_dims_data);

  constexpr int inputs_size = 4;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(output_shape, output_shape_dims), filter_tensor,
      CreateQuantizedTensor(input_data, input_quantized, input_dims,
                            input_scale, input_zero_point),
      CreateQuantizedBiasTensor(bias_data, bias_quantized, bias_dims,
                                input_scale, filter_scale),
      CreateQuantizedTensor(output_data, output_dims, output_scale,
                            output_zero_point)};

  ValidateTransposeConvGoldens(tensors, tensors_size, expected_output_quantized,
                               output_dims_count, conv_params, output_data,
                               1.0f);
}

template <typename T>
void TestTransposeConvQuantized(
    int* input_dims_data, const float* input_data, int16_t* input_quantized,
    float input_scale, int input_zero_point, int* filter_dims_data,
    const float* filter_data, int8_t* filter_quantized, float filter_scale,
    int* bias_dims_data, const float* bias_data, T* bias_quantized,
    float* bias_scales, int* bias_zero_points, int* output_dims_data,
    const float* expected_output_data, int16_t* expected_output_quantized,
    float output_scale, int output_zero_point,
    const AnetRuntimeConvParams* conv_params, int16_t* output_data) {
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* filter_dims = IntArrayFromInts(filter_dims_data);
  AnetRuntimeIntArray* bias_dims = IntArrayFromInts(bias_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  int filter_zero_points[5];
  float filter_scales[5];
  AnetRuntimeAffineQuantization filter_quant;
  AnetRuntimeTensor filter_tensor = CreateSymmetricPerChannelQuantizedTensor(
      filter_data, filter_quantized, filter_dims, filter_scales,
      filter_zero_points, &filter_quant, 0 /* quantized dimension */);
  anet_runtime::Quantize(expected_output_data, expected_output_quantized,
                   output_dims_count, output_scale, 0);

  int output_shape_dims_data[] = {1, 0};
  int32_t* output_shape = nullptr;
  AnetRuntimeIntArray* output_shape_dims = IntArrayFromInts(output_shape_dims_data);

  constexpr int inputs_size = 4;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(output_shape, output_shape_dims), filter_tensor,
      CreateQuantizedTensor(input_data, input_quantized, input_dims,
                            input_scale, input_zero_point),
      CreateQuantizedBiasTensor(bias_data, bias_quantized, bias_dims,
                                input_scale, filter_scale),
      CreateQuantizedTensor(output_data, output_dims, output_scale,
                            output_zero_point)};

  // Tolerance is slightly looser for 8x16 compared with float, since quant
  // error is more pronounced on the finer-grained 16-bit output.
  ValidateTransposeConvGoldens(tensors, tensors_size, expected_output_quantized,
                               output_dims_count, conv_params, output_data,
                               4.0f);
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

template <typename TIO, typename TBIAS>
void TestTransposeConvQuantizedCompressed(
    int* input_dims_data, const float* input_data, TIO* input_quantized,
    float input_scale, int input_zero_point, int* output_dims_data,
    const float* expected_output_data, TIO* expected_output_quantized,
    TIO* output_quantized, float output_scale, int output_zero_point,
    const AnetRuntimeConvParams* conv_params, const unsigned int tolerance,
    const TestCompressionQuantizedInfo<int8_t>* filter_comp_info,
    const TestCompressionQuantizedInfo<TBIAS>* bias_comp_info) {
  // TODO(b/358151309): account for optional bias tensor
  // bool null_bias = comp_info->bias_data == nullptr ? true : false;

  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* filter_dims = IntArrayFromInts(filter_comp_info->dims_data);
  AnetRuntimeIntArray* bias_dims = IntArrayFromInts(bias_comp_info->dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  AnetRuntimeFloatArray* filter_scales =
      FloatArrayFromFloats(filter_comp_info->scales);
  AnetRuntimeIntArray* filter_zero_points =
      IntArrayFromInts(filter_comp_info->zero_points);
  AnetRuntimeFloatArray* bias_scales = FloatArrayFromFloats(bias_comp_info->scales);
  AnetRuntimeIntArray* bias_zero_points =
      IntArrayFromInts(bias_comp_info->zero_points);

  AnetRuntimeAffineQuantization filter_quant = {};
  AnetRuntimeTensor filter_tensor = CreatePerChannelQuantizedTensor(
      filter_comp_info->compressed, filter_dims, filter_scales,
      filter_zero_points, &filter_quant, kTransposeConvQuantizedDimension,
      false /* is_variable */, kAnetRuntimeInt8);
  SymmetricPerChannelQuantize(
      filter_comp_info->data, filter_comp_info->value_table,
      filter_scales->size * filter_comp_info->value_table_stride,
      filter_scales->size, filter_scales->data);

  AnetRuntimeAffineQuantization bias_quant = {};
  AnetRuntimeTensor bias_tensor = CreatePerChannelQuantizedBiasTensor(
      bias_comp_info->compressed, bias_dims, input_scale, filter_scales,
      bias_scales, bias_zero_points, &bias_quant,
      kTransposeConvQuantizedDimension, false /* is_variable */,
      typeToAnetRuntimeType<TBIAS>());
  SymmetricPerChannelQuantize(
      bias_comp_info->data, bias_comp_info->value_table,
      bias_scales->size * bias_comp_info->value_table_stride, bias_scales->size,
      bias_scales->data);

  int output_shape_dims_data[] = {1, 0};
  int32_t* output_shape = nullptr;
  AnetRuntimeIntArray* output_shape_dims = IntArrayFromInts(output_shape_dims_data);

  constexpr int tensors_size = kTransposeConvMaxTensors;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(output_shape, output_shape_dims),
      filter_tensor,
      CreateQuantizedTensor(input_data, input_quantized, input_dims,
                            input_scale, input_zero_point),
      bias_tensor,
      CreateQuantizedTensor(output_quantized, output_dims, output_scale,
                            output_zero_point),
  };

  const int output_dims_count = ElementCount(*output_dims);
  Quantize(expected_output_data, expected_output_quantized, output_dims_count,
           output_scale, output_zero_point);
  ValidateTransposeConvGoldens(tensors, tensors_size, expected_output_quantized,
                               output_dims_count, conv_params, output_quantized,
                               tolerance, filter_comp_info, bias_comp_info);
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(TransposeConvTest, SimpleTestFloat) {
  float output_data[anet_runtime::testing::kOutputElements];

  anet_runtime::testing::TestTransposeConvFloat(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      anet_runtime::testing::kBiasShape, anet_runtime::testing::kBiasData,
      anet_runtime::testing::kOutputShape, anet_runtime::testing::kGoldenData,
      &anet_runtime::testing::common_conv_params, output_data);
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

TEST(TransposeConvTest, SimpleTestFloatCompressed) {
  anet_runtime::testing::TestCompressionInfo<const float> filter_comp_info = {};
  anet_runtime::testing::TestCompressionInfo<const float> bias_comp_info = {};

  filter_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  filter_comp_info.value_table = anet_runtime::testing::kFilterData;
  filter_comp_info.value_table_stride =
      std::extent<decltype(anet_runtime::testing::kFilterData)>::value;
  filter_comp_info.bit_width = anet_runtime::testing::kBinQuantFilterBitWidth;

  bias_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  bias_comp_info.value_table = anet_runtime::testing::kBiasData;
  bias_comp_info.value_table_stride =
      std::extent<decltype(anet_runtime::testing::kBiasData)>::value;
  bias_comp_info.bit_width = anet_runtime::testing::kBinQuantBiasBitWidth;

  float output_data[anet_runtime::testing::kOutputElements];

  anet_runtime::testing::TestTransposeConvFloat(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      anet_runtime::testing::kFilterShape,
      reinterpret_cast<const float*>(anet_runtime::testing::kBinQuantFilterData),
      anet_runtime::testing::kBiasShape,
      reinterpret_cast<const float*>(anet_runtime::testing::kBinQuantBiasData),
      anet_runtime::testing::kOutputShape, anet_runtime::testing::kGoldenData,
      &anet_runtime::testing::common_conv_params, output_data, &filter_comp_info,
      &bias_comp_info);
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

TEST(TransposeConvTest, fusedRELUTest) {
  float output_data[anet_runtime::testing::kOutputElements];
  float golden_data[] = {29,  24,  0, 0, 99,  72,  0,   0,
                         207, 186, 0, 0, 263, 292, 141, 0};
  int filter_shape[] = {4, 1, 3, 3, 1};
  float filter_data[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  int input_shape[] = {4, 1, 4, 4, 1};
  float input_data[] = {1, 2,  -3,  -4,  5,  6,  -7, -8,
                        9, 10, -11, -12, 13, 14, 15, 16};
  AnetRuntimeConvParams conv_params = {kAnetRuntimePaddingSame,  // padding
                                  1,                   // stride_width
                                  1,                   // stride_height
                                  kAnetRuntimeActRelu,
                                  1,
                                  1,
                                  kAnetRuntimeNoType};

  anet_runtime::testing::TestTransposeConvFloat(
      input_shape, input_data, filter_shape, filter_data,
      anet_runtime::testing::kBiasShape, anet_runtime::testing::kBiasData,
      anet_runtime::testing::kOutputShape, golden_data, &conv_params, output_data);
}

TEST(TransposeConvTest, AccuracyWithFusedActivationTest) {
  int output_shape[] = {4, 1, 3, 4, 1};
  float output_data[anet_runtime::testing::kOutputElements];
  float golden_data[] = {1615, 1938, 0, 0, 2584, 1615, 0, 0, 323, 1292, 0, 0};
  int filter_shape[] = {4, 1, 3, 3, 1};
  float filter_data[] = {9, 5, 6, 9, 8, 5, 3, 1, 4};
  int input_shape[] = {4, 1, 1, 2, 1};
  float input_data[] = {323, -521};
  AnetRuntimeConvParams conv_params = {kAnetRuntimePaddingSame,  // padding
                                  3,                   // stride_width
                                  3,                   // stride_height
                                  kAnetRuntimeActRelu,
                                  1,
                                  1,
                                  kAnetRuntimeNoType};

  anet_runtime::testing::TestTransposeConvFloat(
      input_shape, input_data, filter_shape, filter_data,
      anet_runtime::testing::kBiasShape, anet_runtime::testing::kBiasData, output_shape,
      golden_data, &conv_params, output_data);
}

TEST(TransposeConvTest, MultiChannelBiasWithFusedActivationTest) {
  int output_shape[] = {4, 1, 5, 5, 2};
  float output_data[50];
  float golden_data[] = {4,  6,  6,  8,  10, 14, 9,  12, 13, 16, 10, 12, 12,
                         14, 28, 32, 21, 24, 25, 28, 13, 12, 9,  8,  35, 40,
                         45, 52, 57, 64, 0,  0,  0,  0,  0,  0,  39, 44, 47,
                         52, 0,  0,  0,  0,  4,  6,  63, 68, 71, 76};
  int filter_shape[] = {4, 2, 3, 3, 1};
  float filter_data[] = {1, 3, 5, 7, 9,  11, 13, 15, 17,
                         2, 4, 6, 8, 10, 12, 14, 16, 18};
  int input_shape[] = {4, 1, 2, 2, 1};
  float input_data[] = {1, 2, -3, 4};
  int bias_shape[] = {4, 2, 1, 1, 1};
  float bias_data[] = {3, 4};
  AnetRuntimeConvParams conv_params = {kAnetRuntimePaddingValid,  // padding
                                  2,                    // stride_width
                                  2,                    // stride_height
                                  kAnetRuntimeActRelu,
                                  1,
                                  1,
                                  kAnetRuntimeNoType};

  anet_runtime::testing::TestTransposeConvFloat(
      input_shape, input_data, filter_shape, filter_data, bias_shape, bias_data,
      output_shape, golden_data, &conv_params, output_data);
}

TEST(TransposeConvTest, SimpleTestQuantizedPerChannel) {
  int8_t output_data[anet_runtime::testing::kOutputElements];

  const float input_scale = 0.5f;
  const float output_scale = 30.0f;
  const float filter_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int8_t input_quantized[anet_runtime::testing::kInputElements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  int32_t bias_quantized[anet_runtime::testing::kBiasElements];
  int8_t golden_quantized[anet_runtime::testing::kOutputElements];
  int zero_points[anet_runtime::testing::kBiasElements + 1];
  float scales[anet_runtime::testing::kBiasElements + 1];

  anet_runtime::testing::TestTransposeConvQuantized(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      filter_quantized, filter_scale, anet_runtime::testing::kBiasShape,
      anet_runtime::testing::kBiasData, bias_quantized, scales, zero_points,
      anet_runtime::testing::kOutputShape, anet_runtime::testing::kGoldenData,
      golden_quantized, output_scale, output_zero_point,
      &anet_runtime::testing::common_conv_params, output_data);
}

TEST(TransposeConvTest, SimpleTestQuantized16x8PerChannel) {
  int16_t output_data[anet_runtime::testing::kOutputElements];

  const float input_scale = 1.0f;
  const float output_scale = 1.0f;
  const float filter_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[anet_runtime::testing::kInputElements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  std::int64_t bias_quantized[anet_runtime::testing::kBiasElements];
  int16_t golden_quantized[anet_runtime::testing::kOutputElements];
  int zero_points[anet_runtime::testing::kBiasElements + 1];
  float scales[anet_runtime::testing::kBiasElements + 1];

  anet_runtime::testing::TestTransposeConvQuantized(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      filter_quantized, filter_scale, anet_runtime::testing::kBiasShape,
      anet_runtime::testing::kBiasData, bias_quantized, scales, zero_points,
      anet_runtime::testing::kOutputShape, anet_runtime::testing::kGoldenData,
      golden_quantized, output_scale, output_zero_point,
      &anet_runtime::testing::common_conv_params, output_data);
}

TEST(TransposeConvTest, SimpleTestQuantized16x8PerChannelWithInt16Bias) {
  int16_t output_data[anet_runtime::testing::kOutputElements];

  const float input_scale = 1.0f;
  const float output_scale = 1.0f;
  const float filter_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[anet_runtime::testing::kInputElements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  int16_t bias_quantized[anet_runtime::testing::kBiasElements];
  int16_t golden_quantized[anet_runtime::testing::kOutputElements];
  int zero_points[anet_runtime::testing::kBiasElements + 1];
  float scales[anet_runtime::testing::kBiasElements + 1];

  anet_runtime::testing::TestTransposeConvQuantized(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      filter_quantized, filter_scale, anet_runtime::testing::kBiasShape,
      anet_runtime::testing::kBiasData, bias_quantized, scales, zero_points,
      anet_runtime::testing::kOutputShape, anet_runtime::testing::kGoldenData,
      golden_quantized, output_scale, output_zero_point,
      &anet_runtime::testing::common_conv_params, output_data);
}

TEST(TransposeConvTest, InputOutputDifferentTypeIsError) {
  using anet_runtime::testing::CreateQuantizedTensor;
  using anet_runtime::testing::CreateTensor;
  using anet_runtime::testing::IntArrayFromInts;

  AnetRuntimeIntArray* input_dims = IntArrayFromInts(anet_runtime::testing::kInputShape);
  AnetRuntimeIntArray* filter_dims = IntArrayFromInts(anet_runtime::testing::kFilterShape);
  AnetRuntimeIntArray* bias_dims = IntArrayFromInts(anet_runtime::testing::kBiasShape);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(anet_runtime::testing::kOutputShape);
  const int output_dims_count = anet_runtime::ElementCount(*output_dims);
  constexpr int inputs_size = 4;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;

  int8_t output_data[anet_runtime::testing::kOutputElements];

  int output_shape_dims_data[] = {1, 0};
  int32_t* output_shape = nullptr;
  AnetRuntimeIntArray* output_shape_dims = IntArrayFromInts(output_shape_dims_data);

  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(output_shape, output_shape_dims),
      CreateTensor(anet_runtime::testing::kInputData, input_dims),
      CreateTensor(anet_runtime::testing::kFilterData, filter_dims),
      CreateTensor(anet_runtime::testing::kBiasData, bias_dims),
      CreateQuantizedTensor(output_data, output_dims, /*scale=*/1.0f,
                            /*zero_point=*/0),
  };
  EXPECT_EQ(kAnetRuntimeError,
            anet_runtime::testing::InvokeTransposeConv(
                tensors, tensors_size, output_dims_count,
                &anet_runtime::testing::common_conv_params, output_data));
}

TEST(TransposeConvTest, HybridModeIsError) {
  using anet_runtime::testing::CreateQuantizedTensor;
  using anet_runtime::testing::CreateTensor;
  using anet_runtime::testing::IntArrayFromInts;

  AnetRuntimeIntArray* input_dims = IntArrayFromInts(anet_runtime::testing::kInputShape);
  AnetRuntimeIntArray* filter_dims = IntArrayFromInts(anet_runtime::testing::kFilterShape);
  AnetRuntimeIntArray* bias_dims = IntArrayFromInts(anet_runtime::testing::kBiasShape);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(anet_runtime::testing::kOutputShape);
  const int output_dims_count = anet_runtime::ElementCount(*output_dims);

  constexpr int inputs_size = 4;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;

  int8_t filter_data[anet_runtime::testing::kFilterElements] = {};
  float output_data[anet_runtime::testing::kOutputElements];

  int output_shape_dims_data[] = {1, 0};
  int32_t* output_shape = nullptr;
  AnetRuntimeIntArray* output_shape_dims = IntArrayFromInts(output_shape_dims_data);

  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(output_shape, output_shape_dims),
      CreateTensor(anet_runtime::testing::kInputData, input_dims),
      CreateQuantizedTensor(filter_data, filter_dims,
                            /*scale=*/1.0f,
                            /*zero_point=*/0),
      CreateTensor(anet_runtime::testing::kBiasData, bias_dims),
      CreateTensor(output_data, output_dims),
  };

  EXPECT_EQ(kAnetRuntimeError,
            anet_runtime::testing::InvokeTransposeConv(
                tensors, tensors_size, output_dims_count,
                &anet_runtime::testing::common_conv_params, output_data));
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

TEST(TransposeConvTest, SimpleTestQuantizedPerChannelSingleChannelCompressed) {
  // data from AnetRuntime test: SimpleBiasTestQuantizedPerChannelSingleChannel
  const float input_scale = 16.0f / 255.0f;
  const float output_scale = 2.0f;
  const int input_zero_point = -128;
  const int output_zero_point = -128;
  float filter_scales[] = {
      anet_runtime::testing::kNumChannelsQ1,
      9.0f / 127.0f,
  };
  int filter_zero_points[] = {
      anet_runtime::testing::kNumChannelsQ1,
      0,
  };
  // bias scales and zero points will be computed
  float bias_scales[std::extent<decltype(filter_scales)>::value] = {};
  int bias_zero_points[std::extent<decltype(filter_scales)>::value] = {};

  int8_t input_quantized[anet_runtime::testing::kInputElementsQ1];
  int8_t filter_quantized[anet_runtime::testing::kFilterElementsQ1];
  int32_t bias_quantized[anet_runtime::testing::kBiasElementsQ1];
  int8_t golden_quantized[anet_runtime::testing::kOutputElementsQ1];
  int8_t output_quantized[anet_runtime::testing::kOutputElementsQ1];

  anet_runtime::testing::TestCompressionQuantizedInfo<int8_t> filter_comp_info = {};
  anet_runtime::testing::TestCompressionQuantizedInfo<int32_t> bias_comp_info = {};

  filter_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  filter_comp_info.value_table = filter_quantized;
  filter_comp_info.value_table_stride =
      anet_runtime::testing::kFilterElementsQ1 / anet_runtime::testing::kNumChannelsQ1;
  filter_comp_info.bit_width = anet_runtime::testing::kBinQuantFilterBitWidthQ1;
  filter_comp_info.compressed = anet_runtime::testing::kBinQuantFilterDataQ1;
  filter_comp_info.data = anet_runtime::testing::kFilterDataQ1;
  filter_comp_info.dims_data = anet_runtime::testing::kFilterShapeQ1;
  filter_comp_info.scales = filter_scales;
  filter_comp_info.zero_points = filter_zero_points;

  bias_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  bias_comp_info.value_table = bias_quantized;
  bias_comp_info.value_table_stride =
      anet_runtime::testing::kBiasElementsQ1 / anet_runtime::testing::kNumChannelsQ1;
  bias_comp_info.bit_width = anet_runtime::testing::kBinQuantBiasBitWidthQ1;
  bias_comp_info.compressed = anet_runtime::testing::kBinQuantBiasDataQ1;
  bias_comp_info.data = anet_runtime::testing::kBiasDataQ1;
  bias_comp_info.dims_data = anet_runtime::testing::kBiasShapeQ1;
  bias_comp_info.scales = bias_scales;
  bias_comp_info.zero_points = bias_zero_points;

  anet_runtime::testing::TestTransposeConvQuantizedCompressed(
      anet_runtime::testing::kInputShapeQ1, anet_runtime::testing::kInputDataQ1,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kOutputShapeQ1, anet_runtime::testing::kGoldenDataQ1,
      golden_quantized, output_quantized, output_scale, output_zero_point,
      &anet_runtime::testing::common_conv_params, 0, &filter_comp_info,
      &bias_comp_info);
}

TEST(TransposeConvTest,
     SimpleBiasTestQuantizedPerChannelBias16MultiChannelCompressed) {
  // data from AnetRuntime test: SimpleBiasTestQuantizedPerChannel16x8Bias64
  const float input_scale = 4.0f / 127.0f;
  const float output_scale = 128.0f / 65536.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;
  float filter_scales[] = {
      anet_runtime::testing::kNumChannelsQ2,
      7.0f / 127.0f,
      8.0f / 127.0f,
  };
  int filter_zero_points[] = {
      anet_runtime::testing::kNumChannelsQ2,
      0,
      0,
  };
  // bias scales and zero points will be computed
  float bias_scales[std::extent<decltype(filter_scales)>::value] = {};
  int bias_zero_points[std::extent<decltype(filter_scales)>::value] = {};

  int16_t input_quantized[anet_runtime::testing::kInputElementsQ2];
  int8_t filter_quantized[anet_runtime::testing::kBinQuantFilterValueTableElementsQ2];
  int16_t bias_quantized[anet_runtime::testing::kBiasElementsQ2];
  int16_t golden_quantized[anet_runtime::testing::kOutputElementsQ2];
  int16_t output_quantized[anet_runtime::testing::kOutputElementsQ2];

  anet_runtime::testing::TestCompressionQuantizedInfo<int8_t> filter_comp_info = {};
  anet_runtime::testing::TestCompressionQuantizedInfo<int16_t> bias_comp_info = {};

  filter_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  filter_comp_info.value_table = filter_quantized;
  filter_comp_info.value_table_stride =
      anet_runtime::testing::kBinQuantFilterValueTableElementsQ2 /
      anet_runtime::testing::kNumChannelsQ2;
  filter_comp_info.bit_width = anet_runtime::testing::kBinQuantFilterBitWidthQ2;
  filter_comp_info.compressed = anet_runtime::testing::kBinQuantFilterDataQ2;
  filter_comp_info.data = anet_runtime::testing::kBinQuantFilterValueTableQ2;
  filter_comp_info.dims_data = anet_runtime::testing::kFilterShapeQ2;
  filter_comp_info.scales = filter_scales;
  filter_comp_info.zero_points = filter_zero_points;

  bias_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  bias_comp_info.value_table = bias_quantized;
  bias_comp_info.value_table_stride =
      anet_runtime::testing::kBiasElementsQ2 / anet_runtime::testing::kNumChannelsQ2;
  bias_comp_info.bit_width = anet_runtime::testing::kBinQuantBiasBitWidthQ2;
  bias_comp_info.compressed = anet_runtime::testing::kBinQuantBiasDataQ2;
  bias_comp_info.data = anet_runtime::testing::kBiasDataQ2;
  bias_comp_info.dims_data = anet_runtime::testing::kBiasShapeQ2;
  bias_comp_info.scales = bias_scales;
  bias_comp_info.zero_points = bias_zero_points;

  // The quantized output is compared to the expected output (quantized).
  // A tolerance of 81 is approx. 0.1582f which is less than the AnetRuntime
  // tolerance of 0.19f.
  anet_runtime::testing::TestTransposeConvQuantizedCompressed(
      anet_runtime::testing::kInputShapeQ2, anet_runtime::testing::kInputDataQ2,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kOutputShapeQ2, anet_runtime::testing::kGoldenDataQ2,
      golden_quantized, output_quantized, output_scale, output_zero_point,
      &anet_runtime::testing::common_conv_params, 81, &filter_comp_info,
      &bias_comp_info);
}

TEST(TransposeConvTest,
     SimpleBiasTestQuantizedPerChannelBias64MultiChannelCompressed) {
  // data from AnetRuntime test: SimpleBiasTestQuantizedPerChannel16x8Bias64
  const float input_scale = 4.0f / 127.0f;
  const float output_scale = 128.0f / 65536.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;
  float filter_scales[] = {
      anet_runtime::testing::kNumChannelsQ2,
      7.0f / 127.0f,
      8.0f / 127.0f,
  };
  int filter_zero_points[] = {
      anet_runtime::testing::kNumChannelsQ2,
      0,
      0,
  };
  // bias scales and zero points will be computed
  float bias_scales[std::extent<decltype(filter_scales)>::value] = {};
  int bias_zero_points[std::extent<decltype(filter_scales)>::value] = {};

  int16_t input_quantized[anet_runtime::testing::kInputElementsQ2];
  int8_t filter_quantized[anet_runtime::testing::kBinQuantFilterValueTableElementsQ2];
  int64_t bias_quantized[anet_runtime::testing::kBiasElementsQ2];
  int16_t golden_quantized[anet_runtime::testing::kOutputElementsQ2];
  int16_t output_quantized[anet_runtime::testing::kOutputElementsQ2];

  anet_runtime::testing::TestCompressionQuantizedInfo<int8_t> filter_comp_info = {};
  anet_runtime::testing::TestCompressionQuantizedInfo<int64_t> bias_comp_info = {};

  filter_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  filter_comp_info.value_table = filter_quantized;
  filter_comp_info.value_table_stride =
      anet_runtime::testing::kBinQuantFilterValueTableElementsQ2 /
      anet_runtime::testing::kNumChannelsQ2;
  filter_comp_info.bit_width = anet_runtime::testing::kBinQuantFilterBitWidthQ2;
  filter_comp_info.compressed = anet_runtime::testing::kBinQuantFilterDataQ2;
  filter_comp_info.data = anet_runtime::testing::kBinQuantFilterValueTableQ2;
  filter_comp_info.dims_data = anet_runtime::testing::kFilterShapeQ2;
  filter_comp_info.scales = filter_scales;
  filter_comp_info.zero_points = filter_zero_points;

  bias_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  bias_comp_info.value_table = bias_quantized;
  bias_comp_info.value_table_stride =
      anet_runtime::testing::kBiasElementsQ2 / anet_runtime::testing::kNumChannelsQ2;
  bias_comp_info.bit_width = anet_runtime::testing::kBinQuantBiasBitWidthQ2;
  bias_comp_info.compressed = anet_runtime::testing::kBinQuantBiasDataQ2;
  bias_comp_info.data = anet_runtime::testing::kBiasDataQ2;
  bias_comp_info.dims_data = anet_runtime::testing::kBiasShapeQ2;
  bias_comp_info.scales = bias_scales;
  bias_comp_info.zero_points = bias_zero_points;

  // The quantized output is compared to the expected output (quantized).
  // A tolerance of 81 is approx. 0.1582f which is less than the AnetRuntime
  // tolerance of 0.19f.
  anet_runtime::testing::TestTransposeConvQuantizedCompressed(
      anet_runtime::testing::kInputShapeQ2, anet_runtime::testing::kInputDataQ2,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kOutputShapeQ2, anet_runtime::testing::kGoldenDataQ2,
      golden_quantized, output_quantized, output_scale, output_zero_point,
      &anet_runtime::testing::common_conv_params, 81, &filter_comp_info,
      &bias_comp_info);
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

ANET_RUNTIME_MICRO_TESTS_MAIN
