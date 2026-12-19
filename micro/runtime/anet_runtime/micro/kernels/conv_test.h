#ifndef ANET_RUNTIME_MICRO_KERNELS_CONV_TEST_H_
#define ANET_RUNTIME_MICRO_KERNELS_CONV_TEST_H_

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/conv.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/kernels/micro_ops.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {

using micro::kConvBiasTensor;
using micro::kConvInputTensor;
using micro::kConvOutputTensor;
using micro::kConvQuantizedDimension;
using micro::kConvWeightsTensor;

constexpr int kConvMaxTensors = 4;
constexpr int kConvMaxInputTensors = 3;

template <typename T>
AnetRuntimeStatus InvokeConv(AnetRuntimeTensor* tensors, int tensors_size,
                        int output_length, const AnetRuntimeConvParams* conv_params,
                        ANET_MICRO_RUNTIMERegistration registration, T* output_data
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
                        ,
                        const CompressedTensorList* comp_list_p = nullptr

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
) {
  // TODO(b/358165875): support optional bias tensor
  int inputs_array_data[] = {3, 0, 1, 2};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 3};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);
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
void ValidateConvGoldens(
    AnetRuntimeTensor* tensors, int tensors_size, const T* expected_output_data,
    int output_length, const AnetRuntimeConvParams* conv_params,
    ANET_MICRO_RUNTIMERegistration registration, T* output_data, float tolerance = 1e-5
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    ,
    const TestCompressionInfo<TF>* filter_comp_info = nullptr,
    const TestCompressionInfo<TB>* bias_comp_info = nullptr
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
) {
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
  TestCompressedList<kConvMaxInputTensors> tcl;
  if (filter_comp_info != nullptr) {
    ASSERT_EQ(tcl.AddInput(*filter_comp_info, tensors[kConvWeightsTensor],
                           kConvWeightsTensor),
              kAnetRuntimeOk);
  }
  if (bias_comp_info) {
    ASSERT_EQ(tcl.AddInput(*bias_comp_info, tensors[kConvBiasTensor],
                           kConvBiasTensor),
              kAnetRuntimeOk);
  }
  const CompressedTensorList* comp_list_p = tcl.GetCompressedTensorList();
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
  AnetRuntimeStatus status = InvokeConv(tensors, tensors_size, output_length,
                                   conv_params, registration, output_data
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

void ValidateConvFailsDuringPrepare(AnetRuntimeTensor* tensors, int tensors_size,
                                    const AnetRuntimeConvParams* conv_params,
                                    ANET_MICRO_RUNTIMERegistration registration,
                                    void* output_data);

void TestConvFloat(
    int* input_dims_data, const float* input_data, int* filter_dims_data,
    const float* filter_data, int* bias_dims_data, const float* bias_data,
    int* output_dims_data, const float* expected_output_data,
    AnetRuntimeConvParams* conv_params, ANET_MICRO_RUNTIMERegistration registration,
    float* output_data
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    ,
    const TestCompressionInfo<const float>* filter_comp_info = nullptr,
    const TestCompressionInfo<const float>* bias_comp_info = nullptr
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
);

void TestConvQuantizedPerChannel(
    int* input_dims_data, const float* input_data, int8_t* input_quantized,
    float input_scale, int input_zero_point, int* filter_dims_data,
    const float* filter_data, int8_t* filter_data_quantized,
    int* bias_dims_data, const float* bias_data, int32_t* bias_data_quantized,
    float* bias_scales, int* bias_zero_points, int* output_dims_data,
    const float* expected_output_data, int8_t* expected_output_data_quantized,
    float output_scale, int output_zero_point, AnetRuntimeConvParams* conv_params,
    ANET_MICRO_RUNTIMERegistration registration, int8_t* output_data,
    AnetRuntimeType tensor_weight_type = kAnetRuntimeNoType);

void TestConvQuantizedPerChannel(
    int* input_dims_data, const float* input_data, int16_t* input_quantized,
    float input_scale, int input_zero_point, int* filter_dims_data,
    const float* filter_data, int8_t* filter_data_quantized,
    int* bias_dims_data, const float* bias_data,
    std::int64_t* bias_data_quantized, float* bias_scales,
    int* bias_zero_points, int* output_dims_data,
    const float* expected_output_data, int16_t* expected_output_data_quantized,
    float output_scale, int output_zero_point, AnetRuntimeConvParams* conv_params,
    ANET_MICRO_RUNTIMERegistration registration, int16_t* output_data);

void TestConvQuantizedPerChannel(
    int* input_dims_data, const float* input_data, int16_t* input_quantized,
    float input_scale, int input_zero_point, int* filter_dims_data,
    const float* filter_data, int8_t* filter_data_quantized,
    int* bias_dims_data, const float* bias_data, int32_t* bias_data_quantized,
    float* bias_scales, int* bias_zero_points, int* output_dims_data,
    const float* expected_output_data, int16_t* expected_output_data_quantized,
    float output_scale, int output_zero_point, AnetRuntimeConvParams* conv_params,
    ANET_MICRO_RUNTIMERegistration registration, int16_t* output_data);

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

template <typename TIO, typename TBIAS>
void TestConvQuantizedPerChannelCompressed(
    int* input_dims_data, const float* input_data, TIO* input_quantized,
    float input_scale, int input_zero_point, int* output_dims_data,
    const float* expected_output_data, TIO* expected_output_quantized,
    TIO* output_quantized, float output_scale, int output_zero_point,
    const AnetRuntimeConvParams* conv_params, ANET_MICRO_RUNTIMERegistration registration,
    const TestCompressionQuantizedInfo<int8_t>* filter_comp_info,
    const TestCompressionQuantizedInfo<TBIAS>* bias_comp_info) {
  // TODO(b/358165875): account for optional bias tensor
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
      filter_zero_points, &filter_quant, kConvQuantizedDimension,
      false /* is_variable */, kAnetRuntimeInt8);
  SymmetricPerChannelQuantize(
      filter_comp_info->data, filter_comp_info->value_table,
      filter_scales->size * filter_comp_info->value_table_stride,
      filter_scales->size, filter_scales->data);

  AnetRuntimeAffineQuantization bias_quant = {};
  AnetRuntimeTensor bias_tensor = CreatePerChannelQuantizedBiasTensor(
      bias_comp_info->compressed, bias_dims, input_scale, filter_scales,
      bias_scales, bias_zero_points, &bias_quant, kConvQuantizedDimension,
      false /* is_variable */, typeToAnetRuntimeType<TBIAS>());
  SymmetricPerChannelQuantize(
      bias_comp_info->data, bias_comp_info->value_table,
      bias_scales->size * bias_comp_info->value_table_stride, bias_scales->size,
      bias_scales->data);

  constexpr int tensors_size = kConvMaxTensors;
  AnetRuntimeTensor tensors[tensors_size] = {
      CreateQuantizedTensor(input_data, input_quantized, input_dims,
                            input_scale, input_zero_point),
      filter_tensor,
      bias_tensor,
      CreateQuantizedTensor(output_quantized, output_dims, output_scale,
                            output_zero_point),
  };

  const int output_dims_count = ElementCount(*output_dims);
  Quantize(expected_output_data, expected_output_quantized, output_dims_count,
           output_scale, output_zero_point);
  ValidateConvGoldens(tensors, tensors_size, expected_output_quantized,
                      output_dims_count, conv_params, registration,
                      output_quantized, 1.0e-5f /* tolerance */,
                      filter_comp_info, bias_comp_info);
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

}  // namespace testing
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_CONV_TEST_H_
