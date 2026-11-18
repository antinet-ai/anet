#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/depthwise_conv.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/depthwiseconv_float.h"
#include "anet_runtime/micro/kernels/internal/reference/depthwiseconv_uint8.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/depthwise_conv.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_depthwise_conv.h"
#include "anet_runtime/micro/micro_common.h"

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
namespace anet_runtime {
namespace micro {
AnetRuntimeStatus DepthwiseConvPrepareHifi(AnetRuntimeContext* context,
                                      AnetRuntimeNode* node) {
  XtensaDepthwiseConvOpData* data =
      static_cast<XtensaDepthwiseConvOpData*>(node->user_data);
  const auto& params =
      *(static_cast<const AnetRuntimeDepthwiseConvParams*>(node->builtin_data));

  MicroContext* micro_context = GetMicroContext(context);

  // Calculate scratch memory requirements and request scratch buffer
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kConvOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kConvInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter =
      micro_context->AllocateTempInputTensor(node, kConvWeightsTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);

  const RuntimeShape& input_shape = GetTensorShape(input);
  const RuntimeShape& filter_shape = GetTensorShape(filter);
  const RuntimeShape& output_shape = GetTensorShape(output);

  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int input_depth = input_shape.Dims(3);
  const int filter_height = filter_shape.Dims(1);
  const int filter_width = filter_shape.Dims(2);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);

  const int depth_multiplier = params.depth_multiplier;
  const int stride_height = params.stride_height;
  const int stride_width = params.stride_width;
  const int pad_width = data->reference_op_data.padding.width;
  const int pad_height = data->reference_op_data.padding.height;

  int required_scratch = 0;
  // Dilation is currently not supported on HiFi 4 NN Library
  if ((params.dilation_width_factor == 1) &&
      (params.dilation_height_factor == 1)) {
    required_scratch = xa_nn_conv2d_depthwise_getsize(
        input_height, input_width, input_depth, filter_height, filter_width,
        depth_multiplier, stride_width, stride_height, pad_width, pad_height,
        output_height, output_width, PREC_ASYM8S, 0 /* NHWC */);
    ANET_RUNTIME_ENSURE(context, required_scratch > 0);
  }
  ANET_RUNTIME_ENSURE_OK(
      context, context->RequestScratchBufferInArena(
                   context, required_scratch, &data->scratch_tensor_index));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus DepthwiseConvEvalHifiInt8(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                       const AnetRuntimeDepthwiseConvParams& params,
                                       const XtensaDepthwiseConvOpData& data,
                                       const AnetRuntimeEvalTensor* input,
                                       const AnetRuntimeEvalTensor* filter,
                                       const AnetRuntimeEvalTensor* bias,
                                       AnetRuntimeEvalTensor* output) {
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* filter_comp_td =
      micro_context->GetTensorCompressionData(node,
                                              kDepthwiseConvWeightsTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kDepthwiseConvBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  // If dilation is not required use the optimized NN Library kernel.
  // Otherwise call the reference implementation.
  if ((params.dilation_width_factor == 1) &&
      (params.dilation_height_factor == 1) && bias != nullptr) {
    const int stride_width = params.stride_width;
    const int stride_height = params.stride_height;
    const int pad_width = data.reference_op_data.padding.width;
    const int pad_height = data.reference_op_data.padding.height;
    const int depth_multiplier = params.depth_multiplier;
    const int32_t output_activation_min =
        data.reference_op_data.output_activation_min;
    const int32_t output_activation_max =
        data.reference_op_data.output_activation_max;
    ANET_RUNTIME_DCHECK_LE(output_activation_min, output_activation_max);

    const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
    const RuntimeShape& filter_shape = anet_runtime::micro::GetTensorShape(filter);
    const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
    const RuntimeShape& bias_shape = anet_runtime::micro::GetTensorShape(bias);
    ANET_RUNTIME_DCHECK_EQ(input_shape.DimensionsCount(), 4);
    ANET_RUNTIME_DCHECK_EQ(filter_shape.DimensionsCount(), 4);
    ANET_RUNTIME_DCHECK_EQ(output_shape.DimensionsCount(), 4);

    const int batches = MatchingDim(input_shape, 0, output_shape, 0);
    const int output_depth = MatchingDim(filter_shape, 3, output_shape, 3);
    const int input_height = input_shape.Dims(1);
    const int input_width = input_shape.Dims(2);
    const int input_depth = input_shape.Dims(3);
    const int filter_height = filter_shape.Dims(1);
    const int filter_width = filter_shape.Dims(2);
    const int output_height = output_shape.Dims(1);
    const int output_width = output_shape.Dims(2);
    ANET_RUNTIME_DCHECK_EQ(output_depth, input_depth * depth_multiplier);
    ANET_RUNTIME_DCHECK_EQ(bias_shape.FlatSize(), output_depth);

    const int8_t* input_data = anet_runtime::micro::GetTensorData<int8_t>(input);
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    const int8_t* filter_data = anet_runtime::micro::GetTensorData<int8_t>(
        micro_context, filter, filter_comp_td,
        data.reference_op_data.weights_scratch_index);
    const int32_t* bias_data = anet_runtime::micro::GetTensorData<int32_t>(
        micro_context, bias, bias_comp_td,
        data.reference_op_data.bias_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
    const int8_t* filter_data = anet_runtime::micro::GetTensorData<int8_t>(filter);
    const int32_t* bias_data = anet_runtime::micro::GetTensorData<int32_t>(bias);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
    int8_t* output_data = anet_runtime::micro::GetTensorData<int8_t>(output);

    int32_t input_data_format = 0;
    int32_t output_data_format = 0;

    uint8_t* p_scratch = static_cast<uint8_t*>(
        context->GetScratchBuffer(context, data.scratch_tensor_index));

    for (int i = 0; i < batches; i++) {
      ANET_RUNTIME_ENSURE_EQ(
          context,
          xa_nn_conv2d_depthwise_per_chan_sym8sxasym8s(
              &output_data[i * output_height * output_width * output_depth],
              filter_data,
              &input_data[i * input_height * input_width * input_depth],
              bias_data, input_height, input_width, input_depth, filter_height,
              filter_width, depth_multiplier, stride_width, stride_height,
              pad_width, pad_height, output_height, output_width,
              -data.reference_op_data.input_zero_point,
              data.reference_op_data.per_channel_output_multiplier,
              data.reference_op_data.per_channel_output_shift,
              data.reference_op_data.output_zero_point, input_data_format,
              output_data_format, p_scratch),
          0);
    }

    int out_length = batches * output_height * output_width * output_depth;
    ANET_RUNTIME_ENSURE_EQ(context,
                      xa_nn_vec_activation_min_max_8_8(
                          output_data, output_data, output_activation_min,
                          output_activation_max, out_length),
                      0);

    return kAnetRuntimeOk;
  }

  reference_integer_ops::DepthwiseConvPerChannel(
      DepthwiseConvParamsQuantized(params, data.reference_op_data),
      data.reference_op_data.per_channel_output_multiplier,
      data.reference_op_data.per_channel_output_shift,
      anet_runtime::micro::GetTensorShape(input),
      anet_runtime::micro::GetTensorData<int8_t>(input),
      anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorData<int8_t>(
          micro_context, filter, filter_comp_td,
          data.reference_op_data.weights_scratch_index),
      anet_runtime::micro::GetTensorShape(bias),
      anet_runtime::micro::GetOptionalTensorData<int32_t>(
          micro_context, bias, bias_comp_td,
          data.reference_op_data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorData<int8_t>(filter),
      anet_runtime::micro::GetTensorShape(bias),
      anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorShape(output),
      anet_runtime::micro::GetTensorData<int8_t>(output));

  return kAnetRuntimeOk;
}

AnetRuntimeStatus DepthwiseConvEvalHifiInt16(AnetRuntimeContext* context,
                                        AnetRuntimeNode* node,
                                        const AnetRuntimeDepthwiseConvParams& params,
                                        const XtensaDepthwiseConvOpData& data,
                                        const AnetRuntimeEvalTensor* input,
                                        const AnetRuntimeEvalTensor* filter,
                                        const AnetRuntimeEvalTensor* bias,
                                        AnetRuntimeEvalTensor* output) {
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* filter_comp_td =
      micro_context->GetTensorCompressionData(node,
                                              kDepthwiseConvWeightsTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kDepthwiseConvBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  // If dilation is not required use the optimized NN Library kernel.
  // Otherwise call the reference implementation.
  if ((params.dilation_width_factor == 1) &&
      (params.dilation_height_factor == 1) && bias != nullptr) {
    const int stride_width = params.stride_width;
    const int stride_height = params.stride_height;
    const int pad_width = data.reference_op_data.padding.width;
    const int pad_height = data.reference_op_data.padding.height;
    const int depth_multiplier = params.depth_multiplier;
    const int32_t output_activation_min =
        data.reference_op_data.output_activation_min;
    const int32_t output_activation_max =
        data.reference_op_data.output_activation_max;
    ANET_RUNTIME_DCHECK_LE(output_activation_min, output_activation_max);

    const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
    const RuntimeShape& filter_shape = anet_runtime::micro::GetTensorShape(filter);
    const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
    const RuntimeShape& bias_shape = anet_runtime::micro::GetTensorShape(bias);
    ANET_RUNTIME_DCHECK_EQ(input_shape.DimensionsCount(), 4);
    ANET_RUNTIME_DCHECK_EQ(filter_shape.DimensionsCount(), 4);
    ANET_RUNTIME_DCHECK_EQ(output_shape.DimensionsCount(), 4);

    const int batches = MatchingDim(input_shape, 0, output_shape, 0);
    const int output_depth = MatchingDim(filter_shape, 3, output_shape, 3);
    const int input_height = input_shape.Dims(1);
    const int input_width = input_shape.Dims(2);
    const int input_depth = input_shape.Dims(3);
    const int filter_height = filter_shape.Dims(1);
    const int filter_width = filter_shape.Dims(2);
    const int output_height = output_shape.Dims(1);
    const int output_width = output_shape.Dims(2);
    ANET_RUNTIME_DCHECK_EQ(output_depth, input_depth * depth_multiplier);
    ANET_RUNTIME_DCHECK_EQ(bias_shape.FlatSize(), output_depth);

    const int16_t* input_data = anet_runtime::micro::GetTensorData<int16_t>(input);
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    const int8_t* filter_data = anet_runtime::micro::GetTensorData<int8_t>(
        micro_context, filter, filter_comp_td,
        data.reference_op_data.weights_scratch_index);
    const int64_t* bias_data = anet_runtime::micro::GetTensorData<int64_t>(
        micro_context, bias, bias_comp_td,
        data.reference_op_data.bias_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
    const int8_t* filter_data = anet_runtime::micro::GetTensorData<int8_t>(filter);
    const int64_t* bias_data = anet_runtime::micro::GetTensorData<int64_t>(bias);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
    int16_t* output_data = anet_runtime::micro::GetTensorData<int16_t>(output);

    int32_t input_data_format = 0;
    int32_t output_data_format = 0;

    uint8_t* p_scratch = static_cast<uint8_t*>(
        context->GetScratchBuffer(context, data.scratch_tensor_index));

    for (int i = 0; i < batches; i++) {
      ANET_RUNTIME_ENSURE_EQ(
          context,
          xa_nn_conv2d_depthwise_per_chan_sym8sxsym16s(
              &output_data[i * output_height * output_width * output_depth],
              filter_data,
              &input_data[i * input_height * input_width * input_depth],
              bias_data, input_height, input_width, input_depth, filter_height,
              filter_width, depth_multiplier, stride_width, stride_height,
              pad_width, pad_height, output_height, output_width,
              -data.reference_op_data.input_zero_point,
              data.reference_op_data.per_channel_output_multiplier,
              data.reference_op_data.per_channel_output_shift,
              data.reference_op_data.output_zero_point, input_data_format,
              output_data_format, p_scratch),
          0);
    }

    int out_length = batches * output_height * output_width * output_depth;
    ANET_RUNTIME_ENSURE_EQ(context,
                      xa_nn_vec_activation_min_max_16_16(
                          output_data, output_data, output_activation_min,
                          output_activation_max, out_length),
                      0);

    return kAnetRuntimeOk;
  }

  reference_integer_ops::DepthwiseConvPerChannel(
      DepthwiseConvParamsQuantized(params, data.reference_op_data),
      data.reference_op_data.per_channel_output_multiplier,
      data.reference_op_data.per_channel_output_shift,
      anet_runtime::micro::GetTensorShape(input),
      anet_runtime::micro::GetTensorData<int16_t>(input),
      anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorData<int8_t>(
          micro_context, filter, filter_comp_td,
          data.reference_op_data.weights_scratch_index),
      anet_runtime::micro::GetTensorShape(bias),
      anet_runtime::micro::GetOptionalTensorData<int64_t>(
          micro_context, bias, bias_comp_td,
          data.reference_op_data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorData<int8_t>(filter),
      anet_runtime::micro::GetTensorShape(bias),
      anet_runtime::micro::GetOptionalTensorData<int64_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorShape(output),
      anet_runtime::micro::GetTensorData<int16_t>(output));

  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
#endif  // defined(HIFI3) ||defined(HIFI4) || defined(HIFI5)
