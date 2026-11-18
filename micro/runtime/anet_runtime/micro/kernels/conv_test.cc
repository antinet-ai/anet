#include "anet_runtime/micro/kernels/conv_test.h"

#include <type_traits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/kernels/testdata/conv_test_data.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {
// Common inputs and outputs.
constexpr int kInputElements = 16;
static int kInputShape[] = {4, 2, 2, 4, 1};
static const float kInputData[kInputElements] = {1, 1, 1, 1, 2, 2, 2, 2,
                                                 1, 2, 3, 4, 1, 2, 3, 4};

constexpr int kFilterElements = 12;
static int kFilterShape[] = {4, 3, 2, 2, 1};
static const float kFilterData[kFilterElements] = {1,  2, 3,  4,  -1, 1,
                                                   -1, 1, -1, -1, 1,  1};

constexpr int kBiasElements = 3;
static int kBiasShape[] = {1, 3};
static const float kBiasData[kBiasElements] = {1, 2, 3};

constexpr int kOutputElements = 12;
static int kOutputShape[] = {4, 2, 1, 2, 3};
static const float kGoldenData[kOutputElements] = {18, 2, 5, 18, 2, 5,
                                                   17, 4, 3, 37, 4, 3};

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

// compressed filter data for kBinQuant scheme, matches kFilterData
// Align the tensor data the same as a Buffer in the schema
alignas(anet_runtime::MicroArenaBufferAlignment()) constexpr uint8_t
    kBinQuantFilterData[] = {
        0x05, 0x38, 0x20, 0x90, 0x00,
};
constexpr float kBinQuantFilterValueTable[] = {
    1, 2, 3, 4, -1,
};
constexpr size_t kBinQuantFilterValueTableElements =
    std::extent<decltype(kBinQuantFilterValueTable)>::value;
constexpr int kBinQuantFilterBitWidth = 3;
// compressed bias data for kBinQuant scheme, matches kBiasData
// Align the tensor data the same as a Buffer in the schema
alignas(anet_runtime::MicroArenaBufferAlignment()) constexpr uint8_t
    kBinQuantBiasData[] = {0x18};
constexpr int kBinQuantBiasBitWidth = 2;

// Common inputs and outputs for quantized compressed tensor tests.
// Values from AnetRuntime conv_test.cc SimplePerChannelTest.
static int kInputShapeQ1[] = {4, 1, 2, 3, 2};
static const float kInputDataQ1[] = {
    // [1 * 2 * 3 * 2] as [batch, y, x, input_channel]
    3,  2,   // batch = 0, y = 0, x = 0
    1,  -1,  // batch = 0, y = 0, x = 1
    -2, -3,  // batch = 0, y = 0, x = 2
    4,  3,   // batch = 0, y = 1, x = 0
    2,  -2,  // batch = 0, y = 1, x = 1
    -3, -4,  // batch = 0, y = 1, x = 2
};
constexpr size_t kInputElementsQ1 = std::extent<decltype(kInputDataQ1)>::value;

constexpr int kNumChannelsQ1 = 2;
static int kFilterShapeQ1[] = {4, 2, 2, 2, 2};
// Original filter data:
// static constexpr float kFilterDataQ1[] = {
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

static int kBiasShapeQ1[] = {1, 2};
static const float kBiasDataQ1[] = {3, -2};
constexpr size_t kBiasElementsQ1 = std::extent<decltype(kBiasDataQ1)>::value;

static int kOutputShapeQ1[] = {4, 1, 1, 2, 2};
static const float kGoldenDataQ1[] = {31, 64, -57, -46};
constexpr int kOutputElementsQ1 = std::extent<decltype(kGoldenDataQ1)>::value;
static const float kGoldenDataQ1_16[] = {31, 63.99804688, -57, -46};

// compressed filter data for kBinQuant scheme, matches kFilterDataQ1
// Align the tensor data the same as a Buffer in the schema
alignas(16) constexpr uint8_t kBinQuantFilterDataQ1[] = {
    0x05, 0x34, 0xE5, 0xDE, 0x54, 0xC1,
};
constexpr float kBinQuantFilterValueTableQ1[] = {
    1, 2, 3, 4, 5, 6, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
};
constexpr size_t kBinQuantFilterValueTableElementsQ1 =
    std::extent<decltype(kBinQuantFilterValueTableQ1)>::value;
constexpr int kBinQuantFilterBitWidthQ1 = 3;
// compressed bias data for kBinQuant scheme, matches kBiasDataQ1
// Align the tensor data the same as a Buffer in the schema
alignas(16) constexpr uint8_t kBinQuantBiasDataQ1[] = {0x00};
constexpr int kBinQuantBiasBitWidthQ1 = 1;

static AnetRuntimeConvParams common_conv_params_q1 = {
    kAnetRuntimePaddingValid,  // padding
    1,                    // stride_width
    1,                    // stride_height
    kAnetRuntimeActNone,       // activation
    1,                    // dilation_width_factor
    1,                    // dilation_height_factor
    kAnetRuntimeNoType         // quantized_bias_type
};

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

static AnetRuntimeConvParams common_conv_params = {
    kAnetRuntimePaddingValid,  // padding
    2,                    // stride_width
    2,                    // stride_height
    kAnetRuntimeActNone,       // activation
    1,                    // dilation_width_factor
    1,                    // dilation_height_factor
    kAnetRuntimeNoType         // quantized_bias_type
};

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(ConvTest, SimpleTestQuantized4bitPerChannel) {
  const int output_dims_count = 12;
  int8_t output_data[output_dims_count];

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int8_t input_quantized[anet_runtime::testing::kInputElements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  int32_t bias_quantized[anet_runtime::testing::kBiasElements];
  int8_t golden_quantized[anet_runtime::testing::kOutputElements];
  int zero_points[anet_runtime::testing::kBiasElements + 1];
  float scales[anet_runtime::testing::kBiasElements + 1];

  anet_runtime::testing::TestConvQuantizedPerChannel(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      filter_quantized, anet_runtime::testing::kBiasShape, anet_runtime::testing::kBiasData,
      bias_quantized, scales, zero_points, anet_runtime::testing::kOutputShape,
      anet_runtime::testing::kGoldenData, golden_quantized, output_scale,
      output_zero_point, &anet_runtime::testing::common_conv_params,
      anet_runtime::Register_CONV_2D(), output_data, kAnetRuntimeInt4);
}

TEST(ConvTest, SimpleTestQuantizedPerChannel) {
  const int output_dims_count = 12;
  int8_t output_data[output_dims_count];

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int8_t input_quantized[anet_runtime::testing::kInputElements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  int32_t bias_quantized[anet_runtime::testing::kBiasElements];
  int8_t golden_quantized[anet_runtime::testing::kOutputElements];
  int zero_points[anet_runtime::testing::kBiasElements + 1];
  float scales[anet_runtime::testing::kBiasElements + 1];

  anet_runtime::testing::TestConvQuantizedPerChannel(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      filter_quantized, anet_runtime::testing::kBiasShape, anet_runtime::testing::kBiasData,
      bias_quantized, scales, zero_points, anet_runtime::testing::kOutputShape,
      anet_runtime::testing::kGoldenData, golden_quantized, output_scale,
      output_zero_point, &anet_runtime::testing::common_conv_params,
      anet_runtime::Register_CONV_2D(), output_data);
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

TEST(ConvTest, SimpleTestQuantizedPerChannelCompressed) {
  const float input_scale = 0.5f;
  const float output_scale = 0.5f;
  const int input_zero_point = -1;
  const int output_zero_point = -1;
  float filter_scales[] = {anet_runtime::testing::kNumChannelsQ1, 1.0f, 2.0f};
  int filter_zero_points[] = {anet_runtime::testing::kNumChannelsQ1, 0, 0};
  // bias scales and zero points will be computed
  float bias_scales[std::extent<decltype(filter_scales)>::value] = {};
  int bias_zero_points[std::extent<decltype(filter_scales)>::value] = {};

  int8_t input_quantized[anet_runtime::testing::kInputElementsQ1];
  int8_t filter_quantized[anet_runtime::testing::kBinQuantFilterValueTableElementsQ1];
  int32_t bias_quantized[anet_runtime::testing::kBiasElementsQ1];
  int8_t golden_quantized[anet_runtime::testing::kOutputElementsQ1];
  int8_t output_quantized[anet_runtime::testing::kOutputElementsQ1];

  anet_runtime::testing::TestCompressionQuantizedInfo<int8_t> filter_comp_info = {};
  anet_runtime::testing::TestCompressionQuantizedInfo<int32_t> bias_comp_info = {};

  filter_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  filter_comp_info.value_table = filter_quantized;
  filter_comp_info.value_table_stride =
      anet_runtime::testing::kBinQuantFilterValueTableElementsQ1 /
      anet_runtime::testing::kNumChannelsQ1;
  filter_comp_info.bit_width = anet_runtime::testing::kBinQuantFilterBitWidthQ1;
  filter_comp_info.compressed = anet_runtime::testing::kBinQuantFilterDataQ1;
  filter_comp_info.data = anet_runtime::testing::kBinQuantFilterValueTableQ1;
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

  anet_runtime::testing::TestConvQuantizedPerChannelCompressed(
      anet_runtime::testing::kInputShapeQ1, anet_runtime::testing::kInputDataQ1,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kOutputShapeQ1, anet_runtime::testing::kGoldenDataQ1,
      golden_quantized, output_quantized, output_scale, output_zero_point,
      &anet_runtime::testing::common_conv_params_q1, anet_runtime::Register_CONV_2D(),
      &filter_comp_info, &bias_comp_info);
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

TEST(ConvTest, SimpleTestFloat) {
  float output_data[anet_runtime::testing::kOutputElements];

  anet_runtime::testing::TestConvFloat(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      anet_runtime::testing::kBiasShape, anet_runtime::testing::kBiasData,
      anet_runtime::testing::kOutputShape, anet_runtime::testing::kGoldenData,
      &anet_runtime::testing::common_conv_params, anet_runtime::Register_CONV_2D(),
      output_data);
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

TEST(ConvTest, SimpleTestFloatCompressed) {
  anet_runtime::testing::TestCompressionInfo<const float> filter_comp_info = {};
  anet_runtime::testing::TestCompressionInfo<const float> bias_comp_info = {};

  filter_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  filter_comp_info.value_table = anet_runtime::testing::kBinQuantFilterValueTable;
  filter_comp_info.value_table_stride =
      anet_runtime::testing::kBinQuantFilterValueTableElements;
  filter_comp_info.bit_width = anet_runtime::testing::kBinQuantFilterBitWidth;

  bias_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  bias_comp_info.value_table = anet_runtime::testing::kBiasData;
  bias_comp_info.value_table_stride = anet_runtime::testing::kBiasElements;
  bias_comp_info.bit_width = anet_runtime::testing::kBinQuantBiasBitWidth;

  float output_data[anet_runtime::testing::kOutputElements];

  anet_runtime::testing::TestConvFloat(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      anet_runtime::testing::kFilterShape,
      reinterpret_cast<const float*>(anet_runtime::testing::kBinQuantFilterData),
      anet_runtime::testing::kBiasShape,
      reinterpret_cast<const float*>(anet_runtime::testing::kBinQuantBiasData),
      anet_runtime::testing::kOutputShape, anet_runtime::testing::kGoldenData,
      &anet_runtime::testing::common_conv_params, anet_runtime::Register_CONV_2D(),
      output_data, &filter_comp_info, &bias_comp_info);
}

#endif

TEST(ConvTest, InputAndFilterSameWidthHeight) {
  const int output_dims_count = 2;
  float output_data[output_dims_count];

  int kFilterShape[] = {4, 1, 2, 4, 1};
  const float filter_values[] = {1, 2, 3, 4, -1, -1, 1, 1};
  int kBiasShape[] = {1, 1};
  const float bias_values[] = {0};
  int kOutputShape[] = {4, 2, 1, 1, 1};
  const float expected_output[] = {10, 34};

  anet_runtime::testing::TestConvFloat(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData, kFilterShape,
      filter_values, kBiasShape, bias_values, kOutputShape, expected_output,
      &anet_runtime::testing::common_conv_params, anet_runtime::Register_CONV_2D(),
      output_data);
}

TEST(ConvTest, InputOutputDifferentTypeIsError) {
  using anet_runtime::testing::CreateQuantizedTensor;
  using anet_runtime::testing::CreateTensor;
  using anet_runtime::testing::IntArrayFromInts;

  AnetRuntimeIntArray* input_dims = IntArrayFromInts(anet_runtime::testing::kInputShape);
  AnetRuntimeIntArray* filter_dims = IntArrayFromInts(anet_runtime::testing::kFilterShape);
  AnetRuntimeIntArray* bias_dims = IntArrayFromInts(anet_runtime::testing::kBiasShape);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(anet_runtime::testing::kOutputShape);
  const int output_dims_count = anet_runtime::ElementCount(*output_dims);
  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;

  int8_t output_data[anet_runtime::testing::kOutputElements];
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(anet_runtime::testing::kInputData, input_dims),
      CreateTensor(anet_runtime::testing::kFilterData, filter_dims),
      CreateTensor(anet_runtime::testing::kBiasData, bias_dims),
      CreateQuantizedTensor(output_data, output_dims, /*scale=*/0.0f,
                            /*zero_point=*/0),
  };
  EXPECT_EQ(kAnetRuntimeError, anet_runtime::testing::InvokeConv(
                              tensors, tensors_size, output_dims_count,
                              &anet_runtime::testing::common_conv_params,
                              anet_runtime::Register_CONV_2D(), output_data));
}

TEST(ConvTest, HybridModeIsError) {
  using anet_runtime::testing::CreateQuantizedTensor;
  using anet_runtime::testing::CreateTensor;
  using anet_runtime::testing::IntArrayFromInts;

  AnetRuntimeIntArray* input_dims = IntArrayFromInts(anet_runtime::testing::kInputShape);
  AnetRuntimeIntArray* filter_dims = IntArrayFromInts(anet_runtime::testing::kFilterShape);
  AnetRuntimeIntArray* bias_dims = IntArrayFromInts(anet_runtime::testing::kBiasShape);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(anet_runtime::testing::kOutputShape);
  const int output_dims_count = anet_runtime::ElementCount(*output_dims);
  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;

  int8_t filter_data[anet_runtime::testing::kFilterElements] = {};
  float output_data[anet_runtime::testing::kOutputElements];
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(anet_runtime::testing::kInputData, input_dims),
      CreateQuantizedTensor(filter_data, filter_dims,
                            /*scale=*/0.0f,
                            /*zero_point=*/0),
      CreateTensor(anet_runtime::testing::kBiasData, bias_dims),
      CreateTensor(output_data, output_dims),
  };
  EXPECT_EQ(kAnetRuntimeError, anet_runtime::testing::InvokeConv(
                              tensors, tensors_size, output_dims_count,
                              &anet_runtime::testing::common_conv_params,
                              anet_runtime::Register_CONV_2D(), output_data));
}

TEST(ConvTest, SimpleTestQuantized16x8PerChannel64bBias) {
  const int output_dims_count = 12;
  int16_t output_data[output_dims_count];

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[anet_runtime::testing::kInputElements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  std::int64_t bias_quantized[anet_runtime::testing::kBiasElements];
  int16_t golden_quantized[anet_runtime::testing::kOutputElements];
  int zero_points[anet_runtime::testing::kBiasElements + 1];
  float scales[anet_runtime::testing::kBiasElements + 1];

  anet_runtime::testing::TestConvQuantizedPerChannel(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      filter_quantized, anet_runtime::testing::kBiasShape, anet_runtime::testing::kBiasData,
      bias_quantized, scales, zero_points, anet_runtime::testing::kOutputShape,
      anet_runtime::testing::kGoldenData, golden_quantized, output_scale,
      output_zero_point, &anet_runtime::testing::common_conv_params,
      anet_runtime::Register_CONV_2D(), output_data);
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

TEST(ConvTest, SimpleTestQuantized16x8PerChannel64bBiasCompressed) {
  const float input_scale = 128.0f / 65536;
  const float output_scale = 128.0f / 65536;
  const int input_zero_point = 0;
  const int output_zero_point = 0;
  float filter_scales[] = {anet_runtime::testing::kNumChannelsQ1, 1.0f, 2.0f};
  int filter_zero_points[] = {anet_runtime::testing::kNumChannelsQ1, 0, 0};
  // bias scales and zero points will be computed
  float bias_scales[std::extent<decltype(filter_scales)>::value] = {};
  int bias_zero_points[std::extent<decltype(filter_scales)>::value] = {};

  int16_t input_quantized[anet_runtime::testing::kInputElementsQ1];
  int8_t filter_quantized[anet_runtime::testing::kBinQuantFilterValueTableElementsQ1];
  int64_t bias_quantized[anet_runtime::testing::kBiasElementsQ1];
  int16_t golden_quantized[anet_runtime::testing::kOutputElementsQ1];
  int16_t output_quantized[anet_runtime::testing::kOutputElementsQ1];

  anet_runtime::testing::TestCompressionQuantizedInfo<int8_t> filter_comp_info = {};
  anet_runtime::testing::TestCompressionQuantizedInfo<int64_t> bias_comp_info = {};

  filter_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  filter_comp_info.value_table = filter_quantized;
  filter_comp_info.value_table_stride =
      anet_runtime::testing::kBinQuantFilterValueTableElementsQ1 /
      anet_runtime::testing::kNumChannelsQ1;
  filter_comp_info.bit_width = anet_runtime::testing::kBinQuantFilterBitWidthQ1;
  filter_comp_info.compressed = anet_runtime::testing::kBinQuantFilterDataQ1;
  filter_comp_info.data = anet_runtime::testing::kBinQuantFilterValueTableQ1;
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

  anet_runtime::testing::TestConvQuantizedPerChannelCompressed<int16_t, std::int64_t>(
      anet_runtime::testing::kInputShapeQ1, anet_runtime::testing::kInputDataQ1,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kOutputShapeQ1, anet_runtime::testing::kGoldenDataQ1_16,
      golden_quantized, output_quantized, output_scale, output_zero_point,
      &anet_runtime::testing::common_conv_params_q1, anet_runtime::Register_CONV_2D(),
      &filter_comp_info, &bias_comp_info);
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

TEST(ConvTest, SimpleTestQuantized16x8PerChannel32bBias) {
  const int output_dims_count = 12;
  int16_t output_data[output_dims_count];

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[anet_runtime::testing::kInputElements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  int32_t bias_quantized[anet_runtime::testing::kBiasElements];
  int16_t golden_quantized[anet_runtime::testing::kOutputElements];
  int zero_points[anet_runtime::testing::kBiasElements + 1];
  float scales[anet_runtime::testing::kBiasElements + 1];

  anet_runtime::testing::TestConvQuantizedPerChannel(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      filter_quantized, anet_runtime::testing::kBiasShape, anet_runtime::testing::kBiasData,
      bias_quantized, scales, zero_points, anet_runtime::testing::kOutputShape,
      anet_runtime::testing::kGoldenData, golden_quantized, output_scale,
      output_zero_point, &anet_runtime::testing::common_conv_params,
      anet_runtime::Register_CONV_2D(), output_data);
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

TEST(ConvTest, SimpleTestQuantized16x8PerChannel32bBiasCompressed) {
  const float input_scale = 128.0f / 65536;
  const float output_scale = 128.0f / 65536;
  const int input_zero_point = 0;
  const int output_zero_point = 0;
  float filter_scales[] = {anet_runtime::testing::kNumChannelsQ1, 1.0f, 2.0f};
  int filter_zero_points[] = {anet_runtime::testing::kNumChannelsQ1, 0, 0};
  // bias scales and zero points will be computed
  float bias_scales[std::extent<decltype(filter_scales)>::value] = {};
  int bias_zero_points[std::extent<decltype(filter_scales)>::value] = {};

  int16_t input_quantized[anet_runtime::testing::kInputElementsQ1];
  int8_t filter_quantized[anet_runtime::testing::kBinQuantFilterValueTableElementsQ1];
  int32_t bias_quantized[anet_runtime::testing::kBiasElementsQ1];
  int16_t golden_quantized[anet_runtime::testing::kOutputElementsQ1];
  int16_t output_quantized[anet_runtime::testing::kOutputElementsQ1];

  anet_runtime::testing::TestCompressionQuantizedInfo<int8_t> filter_comp_info = {};
  anet_runtime::testing::TestCompressionQuantizedInfo<int32_t> bias_comp_info = {};

  filter_comp_info.scheme = anet_runtime::CompressionScheme::kBinQuant;
  filter_comp_info.value_table = filter_quantized;
  filter_comp_info.value_table_stride =
      anet_runtime::testing::kBinQuantFilterValueTableElementsQ1 /
      anet_runtime::testing::kNumChannelsQ1;
  filter_comp_info.bit_width = anet_runtime::testing::kBinQuantFilterBitWidthQ1;
  filter_comp_info.compressed = anet_runtime::testing::kBinQuantFilterDataQ1;
  filter_comp_info.data = anet_runtime::testing::kBinQuantFilterValueTableQ1;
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

  anet_runtime::testing::TestConvQuantizedPerChannelCompressed(
      anet_runtime::testing::kInputShapeQ1, anet_runtime::testing::kInputDataQ1,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kOutputShapeQ1, anet_runtime::testing::kGoldenDataQ1_16,
      golden_quantized, output_quantized, output_scale, output_zero_point,
      &anet_runtime::testing::common_conv_params_q1, anet_runtime::Register_CONV_2D(),
      &filter_comp_info, &bias_comp_info);
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

TEST(ConvTest, SimpleTestDilatedQuantizedPerChannel) {
  const int output_dims_count = 24;
  int8_t output_data[output_dims_count];

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  const int input_elements = 48;
  int input_shape[] = {4, 2, 4, 6, 1};
  const float input_data[] = {
      // b = 0
      1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4,
      // b = 1
      1, 2, 3, 4, 5, 6, 2, 6, 2, 4, 4, 2, 3, 2, 6, 5, 1, 4, 1, 2, 1, 4, 6, 3};
  const int output_elements = 24;
  int output_shape[] = {4, 2, 2, 2, 3};
  const float golden_data[] = {25, 2, 7, 25, 2, 7, 10, 2, -3, 10, 2, -3,
                               39, 7, 6, 50, 3, 4, 14, 4, -5, 15, 0, -7};

  int8_t input_quantized[input_elements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  int32_t bias_quantized[anet_runtime::testing::kBiasElements];
  int8_t golden_quantized[output_elements];
  int zero_points[anet_runtime::testing::kBiasElements + 1];
  float scales[anet_runtime::testing::kBiasElements + 1];

  AnetRuntimeConvParams conv_params{anet_runtime::testing::common_conv_params};
  conv_params.dilation_width_factor = 3;
  conv_params.dilation_height_factor = 2;

  anet_runtime::testing::TestConvQuantizedPerChannel(
      input_shape, input_data, input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      filter_quantized, anet_runtime::testing::kBiasShape, anet_runtime::testing::kBiasData,
      bias_quantized, scales, zero_points, output_shape, golden_data,
      golden_quantized, output_scale, output_zero_point, &conv_params,
      anet_runtime::Register_CONV_2D(), output_data);
}

TEST(ConvTest, SimpleTestQuantizedPerChannelRelu6) {
  const int output_dims_count = 12;
  int8_t output_data[output_dims_count];

  const float bias_values[] = {1, 2, -3};
  const float golden_data[] = {6, 2, 0, 6, 2, 0, 6, 4, 0, 6, 4, 0};

  const float input_scale = 0.023529f;
  const float output_scale = 0.023529f;
  const int input_zero_point = -128;
  const int output_zero_point = -128;

  int8_t input_quantized[anet_runtime::testing::kInputElements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  int32_t bias_quantized[anet_runtime::testing::kBiasElements];
  int8_t golden_quantized[anet_runtime::testing::kOutputElements];
  int zero_points[anet_runtime::testing::kBiasElements + 1];
  float scales[anet_runtime::testing::kBiasElements + 1];

  anet_runtime::testing::TestConvQuantizedPerChannel(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      filter_quantized, anet_runtime::testing::kBiasShape, bias_values,
      bias_quantized, scales, zero_points, anet_runtime::testing::kOutputShape,
      golden_data, golden_quantized, output_scale, output_zero_point,
      &anet_runtime::testing::common_conv_params, anet_runtime::Register_CONV_2D(),
      output_data);
}

TEST(ConvTest, SimpleTestQuantized16x8PerChannelRelu664bBias) {
  const int output_dims_count = 12;
  int16_t output_data[output_dims_count];

  const float bias_values[] = {1, 2, -3};
  const float golden_data[] = {6, 2, 0, 6, 2, 0, 6, 4, 0, 6, 4, 0};

  const float input_scale = 0.023529f;
  const float output_scale = 0.023529f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[anet_runtime::testing::kInputElements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  std::int64_t bias_quantized[anet_runtime::testing::kBiasElements];
  int16_t golden_quantized[anet_runtime::testing::kOutputElements];
  int zero_points[anet_runtime::testing::kBiasElements + 1];
  float scales[anet_runtime::testing::kBiasElements + 1];

  AnetRuntimeConvParams conv_params{anet_runtime::testing::common_conv_params};
  conv_params.activation = kAnetRuntimeActRelu6;
  anet_runtime::testing::TestConvQuantizedPerChannel(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      filter_quantized, anet_runtime::testing::kBiasShape, bias_values,
      bias_quantized, scales, zero_points, anet_runtime::testing::kOutputShape,
      golden_data, golden_quantized, output_scale, output_zero_point,
      &conv_params, anet_runtime::Register_CONV_2D(), output_data);
}

TEST(ConvTest, SimpleTestQuantized16x8PerChannelRelu632bBias) {
  const int output_dims_count = 12;
  int16_t output_data[output_dims_count];

  const float bias_values[] = {1, 2, -3};
  const float golden_data[] = {6, 2, 0, 6, 2, 0, 6, 4, 0, 6, 4, 0};

  const float input_scale = 0.023529f;
  const float output_scale = 0.023529f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[anet_runtime::testing::kInputElements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  int32_t bias_quantized[anet_runtime::testing::kBiasElements];
  int16_t golden_quantized[anet_runtime::testing::kOutputElements];
  int zero_points[anet_runtime::testing::kBiasElements + 1];
  float scales[anet_runtime::testing::kBiasElements + 1];

  AnetRuntimeConvParams conv_params{anet_runtime::testing::common_conv_params};
  conv_params.activation = kAnetRuntimeActRelu6;
  anet_runtime::testing::TestConvQuantizedPerChannel(
      anet_runtime::testing::kInputShape, anet_runtime::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      anet_runtime::testing::kFilterShape, anet_runtime::testing::kFilterData,
      filter_quantized, anet_runtime::testing::kBiasShape, bias_values,
      bias_quantized, scales, zero_points, anet_runtime::testing::kOutputShape,
      golden_data, golden_quantized, output_scale, output_zero_point,
      &conv_params, anet_runtime::Register_CONV_2D(), output_data);
}

TEST(ConvTest, Kernel1x1QuantizedPerChannel) {
  // conv params:
  // padding, stride_<width,height>, activation, dilation_<width, height>
  AnetRuntimeConvParams conv_params = {
      kAnetRuntimePaddingValid, 1, 1, kAnetRuntimeActNone, 1, 1, kAnetRuntimeNoType};

  int input_shape[] = {4, 1, 2, 2, 4};  // [len,N,H,W,C]
  constexpr int input_elements =
      1 * 2 * 2 *
      4;  // input_shape[1] * input_shape[2] * input_shape[3] * input_shape[4];
  constexpr float input_data[input_elements] = {1, 1, 1, 1, 2, 2, 2, 2,
                                                1, 2, 3, 4, 1, 2, 3, 4};

  int filter_shape[] = {4, 3, 1, 1, 4};
  constexpr int filter_elements =
      3 * 1 * 1 * 4;  //      filter_shape[1] * filter_shape[2] *
                      //      filter_shape[3] * filter_shape[4];
  const float filter_data[filter_elements] = {1,  2, 3,  4,  -1, 1,
                                              -1, 1, -1, -1, 1,  1};

  constexpr int bias_elements = 3;  // filter_shape[1];
  int bias_shape[] = {1, bias_elements};
  constexpr float bias_data[bias_elements] = {1, 2, 3};

  int output_shape[] = {4, 1, 2, 2, bias_elements};
  constexpr int output_elements = 4 * 3;
  int8_t output_data[output_elements];

  const float golden_data[output_elements] = {11, 2, 3, 21, 2, 3,
                                              31, 4, 7, 31, 4, 7};

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int8_t input_quantized[input_elements];
  int8_t filter_quantized[filter_elements];
  int32_t bias_quantized[bias_elements];
  int8_t golden_quantized[output_elements];
  int zero_points[bias_elements + 1];
  float scales[bias_elements + 1];

  anet_runtime::testing::TestConvQuantizedPerChannel(
      input_shape, input_data, input_quantized, input_scale, input_zero_point,
      filter_shape, filter_data, filter_quantized, bias_shape, bias_data,
      bias_quantized, scales, zero_points, output_shape, golden_data,
      golden_quantized, output_scale, output_zero_point, &conv_params,
      anet_runtime::Register_CONV_2D(), output_data);
}

TEST(ConvTest, Kernel1x1QuantizedPerChannelRelu6) {
  // conv params:
  // padding, stride_<width,height>, activation, dilation_<width, height>
  AnetRuntimeConvParams conv_params = {
      kAnetRuntimePaddingValid, 1, 1, kAnetRuntimeActRelu6, 1, 1, kAnetRuntimeNoType};

  int input_shape[] = {4, 1, 2, 2, 4};  // [len,N,H,W,C]
  constexpr int input_elements =
      1 * 2 * 2 *
      4;  // input_shape[1] * input_shape[2] * input_shape[3] * input_shape[4];
  constexpr float input_data[input_elements] = {1, 1, 1, 1, 2, 2, 2, 2,
                                                1, 2, 3, 4, 1, 2, 3, 4};

  int filter_shape[] = {4, 3, 1, 1, 4};
  constexpr int filter_elements =
      3 * 1 * 1 * 4;  //      filter_shape[1] * filter_shape[2] *
                      //      filter_shape[3] * filter_shape[4];
  const float filter_data[filter_elements] = {1,  2, 3,  4,  -1, 1,
                                              -1, 1, -1, -1, 1,  1};

  constexpr int bias_elements = 3;  // filter_shape[1];
  int bias_shape[] = {1, bias_elements};
  constexpr float bias_data[bias_elements] = {1, 2, -3};

  int output_shape[] = {4, 1, 2, 2, bias_elements};
  constexpr int output_elements = 4 * 3;
  int8_t output_data[output_elements];

  const float golden_data[output_elements] = {6, 2, 0, 6, 2, 0,
                                              6, 4, 1, 6, 4, 1};

  const float input_scale = 0.023529f;
  const float output_scale = 0.023529f;
  const int input_zero_point = -128;
  const int output_zero_point = -128;

  int8_t input_quantized[input_elements];
  int8_t filter_quantized[filter_elements];
  int32_t bias_quantized[bias_elements];
  int8_t golden_quantized[output_elements];
  int zero_points[bias_elements + 1];
  float scales[bias_elements + 1];

  anet_runtime::testing::TestConvQuantizedPerChannel(
      input_shape, input_data, input_quantized, input_scale, input_zero_point,
      filter_shape, filter_data, filter_quantized, bias_shape, bias_data,
      bias_quantized, scales, zero_points, output_shape, golden_data,
      golden_quantized, output_scale, output_zero_point, &conv_params,
      anet_runtime::Register_CONV_2D(), output_data);
}

TEST(ConvTest, Kernel1x1Quantized16x8PerChannelRelu6) {
  // conv params:
  // padding, stride_<width,height>, activation, dilation_<width, height>
  AnetRuntimeConvParams conv_params = {
      kAnetRuntimePaddingValid, 1, 1, kAnetRuntimeActRelu6, 1, 1, kAnetRuntimeNoType};

  int input_shape[] = {4, 1, 2, 2, 4};  // [len,N,H,W,C]
  const int input_elements = 1 * 2 * 2 * 4;
  const float input_data[input_elements] = {1, 1, 1, 1, 2, 2, 2, 2,
                                            1, 2, 3, 4, 1, 2, 3, 4};

  int filter_shape[] = {4, 3, 1, 1, 4};
  const int filter_elements = 3 * 1 * 1 * 4;
  const float filter_data[filter_elements] = {1,  2, 3,  4,  -1, 1,
                                              -1, 1, -1, -1, 1,  1};

  const int bias_elements = 3;
  int bias_shape[] = {1, bias_elements};
  const float bias_data[bias_elements] = {1, 2, -3};

  int output_shape[] = {4, 1, 2, 2, bias_elements};
  const int output_elements = 4 * 3;
  int16_t output_data[output_elements];

  const float golden_data[output_elements] = {6, 2, 0, 6, 2, 0,
                                              6, 4, 1, 6, 4, 1};

  const float input_scale = 0.023529f;
  const float output_scale = 0.023529f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[input_elements];
  int8_t filter_quantized[filter_elements];
  std::int64_t bias_quantized[bias_elements];
  int16_t golden_quantized[output_elements];
  int zero_points[bias_elements + 1];
  float scales[bias_elements + 1];

  anet_runtime::testing::TestConvQuantizedPerChannel(
      input_shape, input_data, input_quantized, input_scale, input_zero_point,
      filter_shape, filter_data, filter_quantized, bias_shape, bias_data,
      bias_quantized, scales, zero_points, output_shape, golden_data,
      golden_quantized, output_scale, output_zero_point, &conv_params,
      anet_runtime::Register_CONV_2D(), output_data);
}

TEST(ConvTest, BroadcastPerLayerQuantizationToPerChannelShouldMatchGolden) {
  const int output_dims_count = 12;
  int8_t output_data[output_dims_count];

  const float input_scale = 1.0f;
  const float filter_scale = 1.0f;
  const float output_scale = 1.0f;

  int8_t input_quantized[anet_runtime::testing::kInputElements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  int32_t bias_quantized[anet_runtime::testing::kBiasElements];
  int8_t golden_quantized[anet_runtime::testing::kOutputElements];

  AnetRuntimeIntArray* input_dims =
      anet_runtime::testing::IntArrayFromInts(anet_runtime::testing::kInputShape);
  AnetRuntimeIntArray* filter_dims =
      anet_runtime::testing::IntArrayFromInts(anet_runtime::testing::kFilterShape);
  AnetRuntimeIntArray* bias_dims =
      anet_runtime::testing::IntArrayFromInts(anet_runtime::testing::kBiasShape);
  AnetRuntimeIntArray* output_dims =
      anet_runtime::testing::IntArrayFromInts(anet_runtime::testing::kOutputShape);

  // Create per-layer quantized int8_t input tensor.
  AnetRuntimeTensor input_tensor = anet_runtime::testing::CreateQuantizedTensor(
      anet_runtime::testing::kInputData, input_quantized, input_dims, input_scale, 0);
  int input_zero_points[2] = {1, 0};
  float input_scales[2] = {1, input_scale};
  AnetRuntimeAffineQuantization input_quant = {
      anet_runtime::testing::FloatArrayFromFloats(input_scales),
      anet_runtime::testing::IntArrayFromInts(input_zero_points), 0};
  input_tensor.quantization = {kAnetRuntimeAffineQuantization, &input_quant};

  // Create per-layer quantized int8_t filter tensor.
  AnetRuntimeTensor filter_tensor = anet_runtime::testing::CreateQuantizedTensor(
      anet_runtime::testing::kFilterData, filter_quantized, filter_dims, filter_scale,
      0);
  int filter_zero_points[2] = {1, 0};
  float filter_scales[2] = {1, filter_scale};
  AnetRuntimeAffineQuantization filter_quant = {
      anet_runtime::testing::FloatArrayFromFloats(filter_scales),
      anet_runtime::testing::IntArrayFromInts(filter_zero_points), 0};
  filter_tensor.quantization = {kAnetRuntimeAffineQuantization, &filter_quant};

  // Create per-layer quantized int32_t bias tensor.
  anet_runtime::SymmetricQuantize(anet_runtime::testing::kBiasData, bias_quantized,
                            anet_runtime::testing::kBiasElements,
                            input_scale * output_scale);
  AnetRuntimeTensor bias_tensor =
      anet_runtime::testing::CreateTensor(bias_quantized, bias_dims);

  int bias_zero_points[2] = {1, 0};
  float bias_scales[2] = {1, input_scale * filter_scale};
  AnetRuntimeAffineQuantization bias_quant = {
      anet_runtime::testing::FloatArrayFromFloats(bias_scales),
      anet_runtime::testing::IntArrayFromInts(bias_zero_points), 0};
  bias_tensor.quantization = {kAnetRuntimeAffineQuantization, &bias_quant};

  // Create per-layer quantized int8_t output tensor.
  AnetRuntimeTensor output_tensor = anet_runtime::testing::CreateQuantizedTensor(
      output_data, output_dims, output_scale, 0 /* quantized dimension */);
  int output_zero_points[2] = {1, 0};
  float output_scales[2] = {1, output_scale};
  AnetRuntimeAffineQuantization output_quant = {
      anet_runtime::testing::FloatArrayFromFloats(output_scales),
      anet_runtime::testing::IntArrayFromInts(output_zero_points), 0};
  output_tensor.quantization = {kAnetRuntimeAffineQuantization, &output_quant};

  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      input_tensor,
      filter_tensor,
      bias_tensor,
      output_tensor,
  };

  anet_runtime::Quantize(anet_runtime::testing::kGoldenData, golden_quantized,
                   output_dims_count, output_scale, 0);

  anet_runtime::testing::ValidateConvGoldens(tensors, tensors_size, golden_quantized,
                                       output_dims_count,
                                       &anet_runtime::testing::common_conv_params,
                                       anet_runtime::Register_CONV_2D(), output_data);
}

TEST(ConvTest, Int8Filter1x3x3x1ShouldMatchGoldenEvenInputPaddingSame) {
  using anet_runtime::ElementCount;
  using anet_runtime::kConvFilter1x3x3x1;
  using anet_runtime::kConvGoldenOutput4x4InputPaddingSame2x2;
  using anet_runtime::kConvInput1x4x4x1;
  using anet_runtime::kConvZeroBias;
  using anet_runtime::testing::CreateTensor;
  using anet_runtime::testing::FloatArrayFromFloats;
  using anet_runtime::testing::IntArrayFromInts;
  using anet_runtime::testing::ValidateConvGoldens;

  constexpr int kInDepth = 1;
  constexpr int kOutDepth = 1;

  // Input quantization parameters: same scale and zero point for all input
  // elements.
  constexpr float kInputScale = 0.00392120517f;
  constexpr int kInputZeroPoint = -128;
  float input_scales[] = {1, kInputScale};
  int input_zero_points[] = {1, kInputZeroPoint};
  AnetRuntimeAffineQuantization input_quant = {FloatArrayFromFloats(input_scales),
                                          IntArrayFromInts(input_zero_points),
                                          0};
  // Create input tensor of size 1x4x4x1.
  int input_shape[] = {4, 1, 4, 4, kInDepth};
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_shape);
  AnetRuntimeTensor input_tensor = CreateTensor(kConvInput1x4x4x1, input_dims);
  input_tensor.params = {kInputScale, kInputZeroPoint};
  input_tensor.quantization = {kAnetRuntimeAffineQuantization, &input_quant};

  // Filter quantization parameters.
  int filter_zero_points[kOutDepth + 1] = {kOutDepth, 0};
  float filter_scales[kOutDepth + 1] = {kOutDepth, 0.00448552053f};
  AnetRuntimeAffineQuantization filter_quant;
  filter_quant.scale = FloatArrayFromFloats(filter_scales);
  filter_quant.zero_point = IntArrayFromInts(filter_zero_points);
  filter_quant.quantized_dimension = 0;

  // Create filter tensor of size 1x3x3x1.
  int filter_shape[] = {4, kOutDepth, 3, 3, kInDepth};
  AnetRuntimeIntArray* filter_dims = IntArrayFromInts(filter_shape);
  AnetRuntimeTensor filter_tensor = CreateTensor(kConvFilter1x3x3x1, filter_dims);
  filter_tensor.quantization = {kAnetRuntimeAffineQuantization, &filter_quant};

  // Bias quantization parameters: same zero point, but different scale per
  // output channel.
  int bias_zero_points[kOutDepth + 1] = {kOutDepth, 0};
  float bias_scales[kOutDepth + 1] = {kOutDepth, 0.00001758864f};
  AnetRuntimeAffineQuantization bias_quant;
  bias_quant.scale = FloatArrayFromFloats(bias_scales);
  bias_quant.zero_point = IntArrayFromInts(bias_zero_points);
  bias_quant.quantized_dimension = 0;

  // Create size 1 zero bias tensor.
  int bias_shape[] = {1, kOutDepth};
  AnetRuntimeIntArray* bias_dims = IntArrayFromInts(bias_shape);
  AnetRuntimeTensor bias_tensor = CreateTensor(kConvZeroBias, bias_dims);
  bias_tensor.quantization = {kAnetRuntimeAffineQuantization, &bias_quant};

  // Output quantization parameters: same zero point and scale for all elements.
  const float output_scale = 0.00627814838f;
  const int output_zero_point = -7;
  float output_scales[] = {1, output_scale};
  int output_zero_points[] = {1, output_zero_point};
  AnetRuntimeAffineQuantization output_quant = {FloatArrayFromFloats(output_scales),
                                           IntArrayFromInts(output_zero_points),
                                           0};

  // Create output tensor of 1x2x2x1.
  int8_t output_data[4 * 2 * 2 * kOutDepth];
  int output_shape[] = {4, 1, 2, 2, kOutDepth};
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_shape);
  const int output_dims_count = ElementCount(*output_dims);
  AnetRuntimeTensor output_tensor = CreateTensor(output_data, output_dims);
  output_tensor.params = {output_scale, output_zero_point};
  output_tensor.quantization = {kAnetRuntimeAffineQuantization, &output_quant};

  // The 3 inputs include the input, filter and bias tensors.
  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      input_tensor,
      filter_tensor,
      bias_tensor,
      output_tensor,
  };

  AnetRuntimeConvParams conv_params{anet_runtime::testing::common_conv_params};
  conv_params.padding = kAnetRuntimePaddingSame;

  ValidateConvGoldens(
      tensors, tensors_size, kConvGoldenOutput4x4InputPaddingSame2x2,
      output_dims_count, &conv_params, anet_runtime::Register_CONV_2D(), output_data,
      1.0 /* tolerance */);
}

TEST(ConvTest, Int8Filter1x3x3x1ShouldMatchGoldenOddInputPaddingSame) {
  using anet_runtime::ElementCount;
  using anet_runtime::kConvFilter1x3x3x1;
  using anet_runtime::kConvGoldenOutput5x5InputPaddingSame3x3;
  using anet_runtime::kConvInput1x5x5x1;
  using anet_runtime::kConvZeroBias;
  using anet_runtime::testing::CreateTensor;
  using anet_runtime::testing::FloatArrayFromFloats;
  using anet_runtime::testing::IntArrayFromInts;
  using anet_runtime::testing::ValidateConvGoldens;

  constexpr int kInDepth = 1;
  constexpr int kOutDepth = 1;

  // Input quantization parameters: same scale and zero point for all input
  // elements.
  constexpr float kInputScale = 0.00392120517f;
  constexpr int kInputZeroPoint = -128;
  float input_scales[] = {1, kInputScale};
  int input_zero_points[] = {1, kInputZeroPoint};
  AnetRuntimeAffineQuantization input_quant = {FloatArrayFromFloats(input_scales),
                                          IntArrayFromInts(input_zero_points),
                                          0};
  // Create input tensor of size 1x5x5x1.
  int input_shape[] = {4, 1, 5, 5, kInDepth};
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_shape);
  AnetRuntimeTensor input_tensor = CreateTensor(kConvInput1x5x5x1, input_dims);
  input_tensor.params = {kInputScale, kInputZeroPoint};
  input_tensor.quantization = {kAnetRuntimeAffineQuantization, &input_quant};

  // Filter quantization parameters.
  int filter_zero_points[kOutDepth + 1] = {kOutDepth, 0};
  float filter_scales[kOutDepth + 1] = {kOutDepth, 0.00448552053f};
  AnetRuntimeAffineQuantization filter_quant;
  filter_quant.scale = FloatArrayFromFloats(filter_scales);
  filter_quant.zero_point = IntArrayFromInts(filter_zero_points);
  filter_quant.quantized_dimension = 0;

  // Create filter tensor of size 1x3x3x1.
  int filter_shape[] = {4, kOutDepth, 3, 3, kInDepth};
  AnetRuntimeIntArray* filter_dims = IntArrayFromInts(filter_shape);
  AnetRuntimeTensor filter_tensor = CreateTensor(kConvFilter1x3x3x1, filter_dims);
  filter_tensor.quantization = {kAnetRuntimeAffineQuantization, &filter_quant};

  // Bias quantization parameters: same zero point, but different scale per
  // output channel.
  int bias_zero_points[kOutDepth + 1] = {kOutDepth, 0};
  float bias_scales[kOutDepth + 1] = {kOutDepth, 0.00001758864f};
  AnetRuntimeAffineQuantization bias_quant;
  bias_quant.scale = FloatArrayFromFloats(bias_scales);
  bias_quant.zero_point = IntArrayFromInts(bias_zero_points);
  bias_quant.quantized_dimension = 0;

  // Create size 1 zero bias tensor.
  int bias_shape[] = {1, kOutDepth};
  AnetRuntimeIntArray* bias_dims = IntArrayFromInts(bias_shape);
  AnetRuntimeTensor bias_tensor = CreateTensor(kConvZeroBias, bias_dims);
  bias_tensor.quantization = {kAnetRuntimeAffineQuantization, &bias_quant};

  // Output quantization parameters: same zero point and scale for all elements.
  const float output_scale = 0.00627814838f;
  const int output_zero_point = -7;
  float output_scales[] = {1, output_scale};
  int output_zero_points[] = {1, output_zero_point};
  AnetRuntimeAffineQuantization output_quant = {FloatArrayFromFloats(output_scales),
                                           IntArrayFromInts(output_zero_points),
                                           0};

  // Create output tensor.
  int8_t output_data[4 * 3 * 3 * kOutDepth];
  int output_shape[] = {4, 1, 3, 3, kOutDepth};
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_shape);
  const int output_dims_count = ElementCount(*output_dims);
  AnetRuntimeTensor output_tensor = CreateTensor(output_data, output_dims);
  output_tensor.params = {output_scale, output_zero_point};
  output_tensor.quantization = {kAnetRuntimeAffineQuantization, &output_quant};

  // The 3 inputs include the input, filter and bias tensors.
  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      input_tensor,
      filter_tensor,
      bias_tensor,
      output_tensor,
  };

  AnetRuntimeConvParams conv_params{anet_runtime::testing::common_conv_params};
  conv_params.padding = kAnetRuntimePaddingSame;

  ValidateConvGoldens(
      tensors, tensors_size, kConvGoldenOutput5x5InputPaddingSame3x3,
      output_dims_count, &conv_params, anet_runtime::Register_CONV_2D(), output_data,
      1.0 /* tolerance */);
}

TEST(ConvTest, FilterDimsNotMatchingAffineQuantization) {
  const int output_dims_count = 12;
  int8_t output_data[output_dims_count];

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;

  int8_t input_quantized[anet_runtime::testing::kInputElements];
  int8_t filter_quantized[anet_runtime::testing::kFilterElements];
  int32_t bias_quantized[anet_runtime::testing::kBiasElements];
  int8_t golden_quantized[anet_runtime::testing::kOutputElements];
  int zero_points[anet_runtime::testing::kBiasElements + 1];
  float scales[anet_runtime::testing::kBiasElements + 1];

  AnetRuntimeIntArray* input_dims =
      anet_runtime::testing::IntArrayFromInts(anet_runtime::testing::kInputShape);
  AnetRuntimeIntArray* filter_dims =
      anet_runtime::testing::IntArrayFromInts(anet_runtime::testing::kFilterShape);
  AnetRuntimeIntArray* bias_dims =
      anet_runtime::testing::IntArrayFromInts(anet_runtime::testing::kBiasShape);
  AnetRuntimeIntArray* output_dims =
      anet_runtime::testing::IntArrayFromInts(anet_runtime::testing::kOutputShape);

  int filter_zero_points[5];
  float filter_scales[5];
  AnetRuntimeAffineQuantization filter_quant;
  AnetRuntimeAffineQuantization bias_quant;
  AnetRuntimeTensor input_tensor = anet_runtime::testing::CreateQuantizedTensor(
      anet_runtime::testing::kInputData, input_quantized, input_dims, input_scale, 0);
  AnetRuntimeTensor filter_tensor =
      anet_runtime::testing::CreateSymmetricPerChannelQuantizedTensor(
          anet_runtime::testing::kFilterData, filter_quantized, filter_dims,
          filter_scales, filter_zero_points, &filter_quant,
          0 /* quantized dimension */);
  AnetRuntimeTensor bias_tensor =
      anet_runtime::testing::CreatePerChannelQuantizedBiasTensor(
          anet_runtime::testing::kBiasData, bias_quantized, bias_dims, input_scale,
          &filter_scales[1], scales, zero_points, &bias_quant, 0);
  AnetRuntimeTensor output_tensor = anet_runtime::testing::CreateQuantizedTensor(
      output_data, output_dims, output_scale, 0 /* quantized dimension */);

  float input_scales[] = {1, input_scale};
  int input_zero_points[] = {1, 128};
  AnetRuntimeAffineQuantization input_quant = {
      anet_runtime::testing::FloatArrayFromFloats(input_scales),
      anet_runtime::testing::IntArrayFromInts(input_zero_points), 0};
  input_tensor.quantization = {kAnetRuntimeAffineQuantization, &input_quant};

  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      input_tensor,
      filter_tensor,
      bias_tensor,
      output_tensor,
  };

  anet_runtime::Quantize(anet_runtime::testing::kGoldenData, golden_quantized,
                   output_dims_count, output_scale, 0);

  // Set filter quant to mismatched dimension.
  AnetRuntimeAffineQuantization* quant = reinterpret_cast<AnetRuntimeAffineQuantization*>(
      filter_tensor.quantization.params);

  // Choose arbitrary incorrect scale and zero point sizes which are neither 1
  // (for broadcast case) nor the quantized dimension size.
  quant->scale->size = 2;
  anet_runtime::testing::ValidateConvFailsDuringPrepare(
      tensors, tensors_size, &anet_runtime::testing::common_conv_params,
      anet_runtime::Register_CONV_2D(), output_data);

  // Set scale back to correct dimension, and make zero point array too short.
  quant->scale->size = anet_runtime::testing::kFilterShape[0];
  quant->zero_point->size = 2;
  anet_runtime::testing::ValidateConvFailsDuringPrepare(
      tensors, tensors_size, &anet_runtime::testing::common_conv_params,
      anet_runtime::Register_CONV_2D(), output_data);
}

TEST(ConvTest, Int8Input32x1Filter32x32ShouldMatchGolden) {
  constexpr int kSampleSize = 32;
  constexpr int kNumFilters = 32;
  int input_shape[] = {4, 1, 1, 1, kSampleSize};
  int filter_shape[] = {4, kNumFilters, 1, 1, kSampleSize};
  int bias_shape[] = {1, kSampleSize};
  int output_shape[] = {4, 1, 1, 1, kSampleSize};
  float filter_values[kNumFilters * kSampleSize];
  float input_values[kSampleSize];
  float bias_values[kSampleSize];

  // Generated these outputs using the floating point reference conv kernel.
  // TODO(b/149942509): Do this comparison automatically on random inputs.
  float expected_output[kSampleSize] = {
      5168.000000,  3377.000000,  306.000000,   -4045.000000, -4556.000000,
      -1227.000000, 822.000000,   1591.000000,  5176.000000,  3385.000000,
      314.000000,   -4037.000000, -4548.000000, -1219.000000, 830.000000,
      1599.000000,  5184.000000,  3393.000000,  322.000000,   -4029.000000,
      -4540.000000, -1211.000000, 838.000000,   1607.000000,  5192.000000,
      3401.000000,  330.000000,   -4021.000000, -4532.000000, -1203.000000,
      846.000000,   1615.000000};

  for (int i = 0; i < kSampleSize; i++) {
    bias_values[i] = i;
    // Generate inputs from -16 to 15.
    input_values[i] = i - 16;
  }

  // Generate samples of varying values between -128 and 127.
  for (int i = 0; i < kNumFilters * kSampleSize; i++) {
    filter_values[i] = (i * 25) % 256 - 128;
  }

  AnetRuntimeConvParams conv_params;
  conv_params.activation = kAnetRuntimeActNone;
  conv_params.dilation_height_factor = 1;
  conv_params.dilation_width_factor = 1;
  conv_params.stride_height = 1;
  conv_params.stride_width = 1;
  conv_params.padding = kAnetRuntimePaddingValid;

  AnetRuntimeIntArray* input_dims = anet_runtime::testing::IntArrayFromInts(input_shape);
  AnetRuntimeIntArray* filter_dims = anet_runtime::testing::IntArrayFromInts(filter_shape);
  AnetRuntimeIntArray* bias_dims = anet_runtime::testing::IntArrayFromInts(bias_shape);
  AnetRuntimeIntArray* output_dims = anet_runtime::testing::IntArrayFromInts(output_shape);
  const int output_dims_count = anet_runtime::ElementCount(*output_dims);

  // Quantization Parameters.  All scales except output are 1.0, and all zero
  // points are 0. This direct-maps the values to floating point and makes it
  // easy to reason about them.
  int input_zero_point = 0;
  float input_scale = 1.0f;
  int filter_zero_point = 0;
  float filter_scale = 1.0f;
  int output_zero_point = 0;
  // Output scale of 50 is needed to accommodate a float range of [-6400, 6350]
  float output_scale = 50.0f;

  // Create per-tensor quantized int8_t input tensor.
  int8_t input_quantized[kSampleSize];
  AnetRuntimeTensor input_tensor = anet_runtime::testing::CreateQuantizedTensor(
      input_values, input_quantized, input_dims, input_scale, input_zero_point);
  // Set zero point and scale arrays with a single element for each.
  int input_zero_points[] = {1, input_zero_point};
  float input_scales[] = {1, input_scale};
  AnetRuntimeAffineQuantization input_quant = {
      anet_runtime::testing::FloatArrayFromFloats(input_scales),
      anet_runtime::testing::IntArrayFromInts(input_zero_points), 0};
  input_tensor.quantization = {kAnetRuntimeAffineQuantization, &input_quant};

  // Create per-tensor quantized int8_t filter tensor.
  int8_t filter_quantized[kNumFilters * kSampleSize];
  AnetRuntimeTensor filter_tensor = anet_runtime::testing::CreateQuantizedTensor(
      filter_values, filter_quantized, filter_dims, filter_scale,
      filter_zero_point);
  // Set zero point and scale arrays with a single element for each.
  int filter_zero_points[] = {1, filter_zero_point};
  float filter_scales[] = {1, filter_scale};
  AnetRuntimeAffineQuantization filter_quant = {
      anet_runtime::testing::FloatArrayFromFloats(filter_scales),
      anet_runtime::testing::IntArrayFromInts(filter_zero_points), 0};
  filter_tensor.quantization = {kAnetRuntimeAffineQuantization, &filter_quant};

  // Create per-tensor quantized int32_t bias tensor.
  int32_t bias_quantized[kSampleSize];
  anet_runtime::SymmetricQuantize(bias_values, bias_quantized, kSampleSize,
                            input_scale * output_scale);
  AnetRuntimeTensor bias_tensor =
      anet_runtime::testing::CreateTensor(bias_quantized, bias_dims);

  // There is a single zero point of 0, and a single scale of
  // input_scale * filter_scale.
  int bias_zero_points[] = {1, 0};
  float bias_scales[] = {1, input_scale * filter_scale};
  AnetRuntimeAffineQuantization bias_quant = {
      anet_runtime::testing::FloatArrayFromFloats(bias_scales),
      anet_runtime::testing::IntArrayFromInts(bias_zero_points), 0};
  bias_tensor.quantization = {kAnetRuntimeAffineQuantization, &bias_quant};

  // Create per-tensor quantized int8_t output tensor.
  int8_t output_quantized[kSampleSize];
  AnetRuntimeTensor output_tensor = anet_runtime::testing::CreateQuantizedTensor(
      output_quantized, output_dims, output_scale, output_zero_point);
  // Set zero point and scale arrays with a single element for each.
  int output_zero_points[] = {1, output_zero_point};
  float output_scales[] = {1, output_scale};
  AnetRuntimeAffineQuantization output_quant = {
      anet_runtime::testing::FloatArrayFromFloats(output_scales),
      anet_runtime::testing::IntArrayFromInts(output_zero_points), 0};
  output_tensor.quantization = {kAnetRuntimeAffineQuantization, &output_quant};

  // The 3 inputs include the input, filter and bias tensors.
  constexpr int kInputsSize = 3;
  constexpr int kOutputsSize = 1;
  constexpr int kTensorsSize = kInputsSize + kOutputsSize;
  AnetRuntimeTensor tensors[kTensorsSize] = {
      input_tensor,
      filter_tensor,
      bias_tensor,
      output_tensor,
  };

  int8_t golden_quantized[kSampleSize];
  anet_runtime::Quantize(expected_output, golden_quantized, output_dims_count,
                   output_scale, output_zero_point);

  // Rounding errors due to quantization should not exceed 1.
  constexpr int kQuantizationTolerance = 1;

  anet_runtime::testing::ValidateConvGoldens(
      tensors, kTensorsSize, golden_quantized, output_dims_count, &conv_params,
      anet_runtime::Register_CONV_2D(), output_quantized, kQuantizationTolerance);
}

// This test is created based on
// removed-link
// Input, output and filter are all 8 bits.
// Filter tensor is of dimension 8x3x3x3 with different scales per output
// channel. Some arbitrary parameters come from the above issue.
TEST(ConvTest, Int8Filter8x3x3x3PerChannelScaleRelu6ShouldMatchGolden) {
  using anet_runtime::ElementCount;
  using anet_runtime::kConvBiasQuantized8;
  using anet_runtime::kConvFilter8x3x3x3;
  using anet_runtime::kConvGoldenOutput1x16x16x8;
  using anet_runtime::kConvInput1x32x32x3;
  using anet_runtime::testing::CreateTensor;
  using anet_runtime::testing::FloatArrayFromFloats;
  using anet_runtime::testing::IntArrayFromInts;
  using anet_runtime::testing::ValidateConvGoldens;

  constexpr int kInDepth = 3;
  constexpr int kOutDepth = 8;

  // Input quantization parameters: same scale and zero point for all input
  // elements.
  constexpr float kInputScale = 0.00784313772f;
  constexpr int kInputZeroPoint = -1;
  float input_scales[] = {1, kInputScale};
  int input_zero_points[] = {1, kInputZeroPoint};
  AnetRuntimeAffineQuantization input_quant = {FloatArrayFromFloats(input_scales),
                                          IntArrayFromInts(input_zero_points),
                                          0};
  // Create input tensor of size 1x32x32x3.
  int input_shape[] = {4, 1, 32, 32, kInDepth};
  AnetRuntimeIntArray* input_dims = IntArrayFromInts(input_shape);
  AnetRuntimeTensor input_tensor = CreateTensor(kConvInput1x32x32x3, input_dims);
  input_tensor.params = {kInputScale, kInputZeroPoint};
  input_tensor.quantization = {kAnetRuntimeAffineQuantization, &input_quant};

  // Filter quantization parameters: same zero point, but different scale per
  // output channel.
  int filter_zero_points[kOutDepth + 1] = {kOutDepth, 0, 0, 0, 0, 0, 0, 0, 0};
  float filter_scales[kOutDepth + 1] = {
      kOutDepth,      2.18926089e-05, 0.00453596329,
      0.000504297379, 0.00184638216,  0.00596635276,
      0.000199135626, 0.0047677448,   0.00193942268};
  AnetRuntimeAffineQuantization filter_quant;
  filter_quant.scale = FloatArrayFromFloats(filter_scales);
  filter_quant.zero_point = IntArrayFromInts(filter_zero_points);
  filter_quant.quantized_dimension = 0;

  // Create filter tensor of size 8x3x3x3.
  int filter_shape[] = {4, kOutDepth, 3, 3, kInDepth};
  AnetRuntimeIntArray* filter_dims = IntArrayFromInts(filter_shape);
  AnetRuntimeTensor filter_tensor = CreateTensor(kConvFilter8x3x3x3, filter_dims);
  filter_tensor.quantization = {kAnetRuntimeAffineQuantization, &filter_quant};

  // Bias quantization parameters: same zero point, but different scale per
  // output channel.
  int bias_zero_points[kOutDepth + 1] = {kOutDepth, 0, 0, 0, 0, 0, 0, 0, 0};
  float bias_scales[kOutDepth + 1] = {
      kOutDepth,      1.71706745e-07, 3.5576184e-05,
      3.95527377e-06, 1.44814294e-05, 4.67949249e-05,
      1.56184819e-06, 3.73940784e-05, 1.52111588e-05};
  AnetRuntimeAffineQuantization bias_quant;
  bias_quant.scale = FloatArrayFromFloats(bias_scales);
  bias_quant.zero_point = IntArrayFromInts(bias_zero_points);
  bias_quant.quantized_dimension = 0;

  // Create per output channel bias of size 8
  int bias_shape[] = {1, kOutDepth};
  AnetRuntimeIntArray* bias_dims = IntArrayFromInts(bias_shape);
  AnetRuntimeTensor bias_tensor = CreateTensor(kConvBiasQuantized8, bias_dims);
  bias_tensor.quantization = {kAnetRuntimeAffineQuantization, &bias_quant};

  // Output quantization parameters: same zero point and scale for all elements.
  const float output_scale = 0.0235294122f;
  const int output_zero_point = -128;
  float output_scales[] = {1, output_scale};
  int output_zero_points[] = {1, output_zero_point};
  AnetRuntimeAffineQuantization output_quant = {FloatArrayFromFloats(output_scales),
                                           IntArrayFromInts(output_zero_points),
                                           0};

  // Create output tensor of 16x16x8
  int8_t output_data[1 * 16 * 16 * kOutDepth];
  int output_shape[] = {4, 1, 16, 16, kOutDepth};
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_shape);
  const int output_dims_count = ElementCount(*output_dims);
  AnetRuntimeTensor output_tensor = CreateTensor(output_data, output_dims);
  output_tensor.params = {output_scale, output_zero_point};
  output_tensor.quantization = {kAnetRuntimeAffineQuantization, &output_quant};

  // The 3 inputs include the input, filter and bias tensors.
  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      input_tensor,
      filter_tensor,
      bias_tensor,
      output_tensor,
  };

  AnetRuntimeConvParams conv_params{anet_runtime::testing::common_conv_params};
  conv_params.activation = kAnetRuntimeActRelu6;

  ValidateConvGoldens(tensors, tensors_size, kConvGoldenOutput1x16x16x8,
                      output_dims_count, &conv_params,
                      anet_runtime::Register_CONV_2D(), output_data,
                      1.0 /* tolerance */);
}

ANET_RUNTIME_MICRO_TESTS_MAIN