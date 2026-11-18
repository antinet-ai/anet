#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/conv.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_conv.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus ConvPrepareHifi(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  XtensaConvOpData* data = static_cast<XtensaConvOpData*>(node->user_data);
  const auto params = static_cast<const AnetRuntimeConvParams*>(node->builtin_data);

  MicroContext* micro_context = GetMicroContext(context);

  // Calculate scratch memory requirements and request scratch buffer
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kConvOutputTensor);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kConvInputTensor);
  AnetRuntimeTensor* filter =
      micro_context->AllocateTempInputTensor(node, kConvWeightsTensor);
  AnetRuntimeTensor* bias =
      micro_context->AllocateTempInputTensor(node, kConvBiasTensor);

  const RuntimeShape& input_shape = GetTensorShape(input);
  const RuntimeShape& filter_shape = GetTensorShape(filter);
  const RuntimeShape& output_shape = GetTensorShape(output);

  // Check if the Xtensa optimized code can be used
  // HIFI4 and HIFI5 do not allow bias data pointer to be nullptr
  /* TODO(b/277112516): Dilation is currently not supported on HiFi 4 NN Library
   */
  bool inputs_and_bias_ok = bias != nullptr;
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
  inputs_and_bias_ok =
      inputs_and_bias_ok &&
      (input->type == kAnetRuntimeInt8 ||
       (input->type == kAnetRuntimeInt16 && bias->type == kAnetRuntimeInt64));
#else
  inputs_and_bias_ok = inputs_and_bias_ok && (input->type == kAnetRuntimeInt8);
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
  if (!(inputs_and_bias_ok && params->dilation_width_factor == 1 &&
        params->dilation_height_factor == 1 &&
        input_shape.Dims(1) >= filter_shape.Dims(1) &&
        input_shape.Dims(2) >= filter_shape.Dims(2))) {
    micro_context->DeallocateTempAnetRuntimeTensor(input);
    micro_context->DeallocateTempAnetRuntimeTensor(filter);
    micro_context->DeallocateTempAnetRuntimeTensor(output);
    if (bias != nullptr) {
      micro_context->DeallocateTempAnetRuntimeTensor(bias);
    }
    return kAnetRuntimeOk;
  }

  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int input_depth = MatchingDim(input_shape, 3, filter_shape, 3);
  const int filter_height = filter_shape.Dims(1);
  const int filter_width = filter_shape.Dims(2);
  const int filter_depth = filter_shape.Dims(3);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);
  const int output_channels = output_shape.Dims(3);
  const int stride_height = params->stride_height;
  const int stride_width = params->stride_width;
  const int pad_height = data->reference_op_data.padding.height;
  const int pad_width = data->reference_op_data.padding.width;

  int required_scratch = 0;
  // TODO(b/277112516): Dilation is currently not supported on HiFi 4 NN Library
  if ((params->dilation_width_factor == 1) &&
      (params->dilation_height_factor == 1)) {
    if (input->type == kAnetRuntimeInt8) {
      required_scratch = xa_nn_conv2d_std_getsize(
          input_height, input_width, input_depth, filter_height, filter_width,
          filter_depth, stride_height, pad_height, stride_width, pad_width,
          output_height, output_width, output_channels, PREC_ASYM8S, PREC_SYM8S,
          1, 1, 0);
      ANET_RUNTIME_ENSURE(context, required_scratch > 0);
    }
    if (input->type == kAnetRuntimeInt16) {
      required_scratch = xa_nn_conv2d_std_getsize(
          input_height, input_width, input_depth, filter_height, filter_width,
          filter_depth, stride_height, pad_height, stride_width, pad_width,
          output_height, output_width, output_channels, PREC_SYM16S, PREC_SYM8S,
          1, 1, 0);
      ANET_RUNTIME_ENSURE(context, required_scratch > 0);
    }
  }
  ANET_RUNTIME_ENSURE_OK(
      context, context->RequestScratchBufferInArena(
                   context, required_scratch, &data->scratch_tensor_index));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  if (bias != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(bias);
  }
  return kAnetRuntimeOk;
}

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
AnetRuntimeStatus ConvEvalHifiInt16(AnetRuntimeContext* context, AnetRuntimeNode* node,
                               const AnetRuntimeConvParams& params,
                               const XtensaConvOpData& data,
                               const AnetRuntimeEvalTensor* input,
                               const AnetRuntimeEvalTensor* filter,
                               const AnetRuntimeEvalTensor* bias,
                               AnetRuntimeEvalTensor* output) {
  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const RuntimeShape& filter_shape = anet_runtime::micro::GetTensorShape(filter);
  const int stride_width = params.stride_width;
  const int stride_height = params.stride_height;
  const int pad_width = data.reference_op_data.padding.width;
  const int pad_height = data.reference_op_data.padding.height;
  const int32_t output_activation_min =
      data.reference_op_data.output_activation_min;
  const int32_t output_activation_max =
      data.reference_op_data.output_activation_max;

  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int input_depth = MatchingDim(input_shape, 3, filter_shape, 3);
  const int output_depth = MatchingDim(filter_shape, 0, output_shape, 3);
  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int filter_height = filter_shape.Dims(1);
  const int filter_width = filter_shape.Dims(2);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* weights_comp_td =
      micro_context->GetTensorCompressionData(node, kConvWeightsTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kConvBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  const int16_t* input_data = anet_runtime::micro::GetTensorData<int16_t>(input);
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
  const int8_t* filter_data = anet_runtime::micro::GetTensorData<int8_t>(
      micro_context, filter, weights_comp_td,
      data.reference_op_data.weights_scratch_index);
  const int64_t* bias_data = anet_runtime::micro::GetOptionalTensorData<int64_t>(
      micro_context, bias, bias_comp_td,
      data.reference_op_data.bias_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
  const int8_t* filter_data = anet_runtime::micro::GetTensorData<int8_t>(filter);
  const int64_t* bias_data =
      anet_runtime::micro::GetOptionalTensorData<int64_t>(bias);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
  int16_t* output_data = anet_runtime::micro::GetTensorData<int16_t>(output);

  int output_data_format = 0;
  int out_length = output_height * output_width * output_depth;
  if (filter_height == 1 && filter_width == 1) {
    for (int batch = 0; batch < batches; ++batch) {
      int16_t* p_out_temp;
      p_out_temp = &output_data[batch * out_length];

      ANET_RUNTIME_ENSURE_EQ(
          context,
          xa_nn_conv2d_pointwise_per_chan_sym8sxsym16s(
              p_out_temp, const_cast<WORD8*>(filter_data),
              const_cast<WORD16*>(&input_data[batch * input_height *
                                              input_width * input_depth]),
              const_cast<WORD64*>(bias_data), input_height, input_width,
              input_depth, output_depth, 0,
              data.reference_op_data.per_channel_output_multiplier,
              data.reference_op_data.per_channel_output_shift, 0,
              output_data_format),
          0);

      ANET_RUNTIME_ENSURE_EQ(context,
                        xa_nn_vec_activation_min_max_16_16(
                            p_out_temp, p_out_temp, output_activation_min,
                            output_activation_max, out_length),
                        0);
    }
  } else {
    void* p_scratch = static_cast<void*>(
        context->GetScratchBuffer(context, data.scratch_tensor_index));
    for (int batch = 0; batch < batches; ++batch) {
      int16_t* p_out_temp;
      p_out_temp = &output_data[batch * out_length];

      {
        ANET_RUNTIME_ENSURE_EQ(
            context,
            xa_nn_conv2d_std_per_chan_sym8sxsym16s(
                p_out_temp,
                &input_data[batch * input_height * input_width * input_depth],
                const_cast<int8_t*>(filter_data),  // filter_data,
                bias_data, input_height, input_width, input_depth,
                filter_height, filter_width, output_depth, stride_width,
                stride_height, pad_width, pad_height, output_height,
                output_width, 0,
                data.reference_op_data.per_channel_output_multiplier,
                data.reference_op_data.per_channel_output_shift, 0,
                output_data_format, static_cast<void*>(p_scratch)),
            0);
      }
      ANET_RUNTIME_ENSURE_EQ(context,
                        xa_nn_vec_activation_min_max_16_16(
                            p_out_temp, p_out_temp, output_activation_min,
                            output_activation_max, out_length),
                        0);
    }
  }

  return kAnetRuntimeOk;
}
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)

AnetRuntimeStatus ConvEvalHifiInt8(AnetRuntimeContext* context, AnetRuntimeNode* node,
                              const AnetRuntimeConvParams& params,
                              const XtensaConvOpData& data,
                              const AnetRuntimeEvalTensor* input,
                              const AnetRuntimeEvalTensor* filter,
                              const AnetRuntimeEvalTensor* bias,
                              AnetRuntimeEvalTensor* output) {
  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const RuntimeShape& filter_shape = anet_runtime::micro::GetTensorShape(filter);
  const int32_t input_offset = -data.reference_op_data.input_zero_point;
  const int32_t output_offset = data.reference_op_data.output_zero_point;
  const int stride_width = params.stride_width;
  const int stride_height = params.stride_height;
  const int pad_width = data.reference_op_data.padding.width;
  const int pad_height = data.reference_op_data.padding.height;
  const int32_t output_activation_min =
      data.reference_op_data.output_activation_min;
  const int32_t output_activation_max =
      data.reference_op_data.output_activation_max;

  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int input_depth = MatchingDim(input_shape, 3, filter_shape, 3);
  const int output_depth = MatchingDim(filter_shape, 0, output_shape, 3);
  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int filter_height = filter_shape.Dims(1);
  const int filter_width = filter_shape.Dims(2);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* weights_comp_td =
      micro_context->GetTensorCompressionData(node, kConvWeightsTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kConvBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  const int8_t* input_data = anet_runtime::micro::GetTensorData<int8_t>(input);
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
  const int32_t* bias_data = anet_runtime::micro::GetOptionalTensorData<int32_t>(
      micro_context, bias, bias_comp_td,
      data.reference_op_data.bias_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
  const int32_t* bias_data =
      anet_runtime::micro::GetOptionalTensorData<int32_t>(bias);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
  int8_t* output_data = anet_runtime::micro::GetTensorData<int8_t>(output);

  const int8_t* filter_data;
  if (filter->type == kAnetRuntimeInt4) {
    int8_t* unpacked_filter_data =
        static_cast<int8_t*>(context->GetScratchBuffer(
            context, data.reference_op_data.filter_buffer_index));
    anet_runtime::micro::tensor_utils::UnpackDenseInt4IntoInt8(
        anet_runtime::micro::GetTensorData<int8_t>(filter),
        anet_runtime::micro::GetTensorShape(filter).FlatSize(), unpacked_filter_data);
    filter_data = unpacked_filter_data;
  } else {
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    filter_data = anet_runtime::micro::GetTensorData<int8_t>(
        micro_context, filter, weights_comp_td,
        data.reference_op_data.weights_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
    filter_data = anet_runtime::micro::GetTensorData<int8_t>(filter);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
  }

  int output_data_format = 0;
  int out_length = output_height * output_width * output_depth;

  if (filter_height == 1 && filter_width == 1) {
    for (int batch = 0; batch < batches; ++batch) {
      int8_t* p_out_temp;
      p_out_temp = &output_data[batch * out_length];

      ANET_RUNTIME_ENSURE_EQ(
          context,

          xa_nn_conv2d_pointwise_per_chan_sym8sxasym8s(
              p_out_temp, const_cast<WORD8*>(filter_data),
              const_cast<WORD8*>(&input_data[batch * input_height *
                                             input_width * input_depth]),
              const_cast<WORD32*>(bias_data), input_height, input_width,
              input_depth, output_depth, input_offset,
              data.reference_op_data.per_channel_output_multiplier,
              data.reference_op_data.per_channel_output_shift, output_offset,
              output_data_format),
          0);

      ANET_RUNTIME_ENSURE_EQ(context,
                        xa_nn_vec_activation_min_max_8_8(
                            p_out_temp, p_out_temp, output_activation_min,
                            output_activation_max, out_length),
                        0);
    }
  } else {
    void* p_scratch = static_cast<void*>(
        context->GetScratchBuffer(context, data.scratch_tensor_index));

    for (int batch = 0; batch < batches; ++batch) {
      int8_t* p_out_temp;
      p_out_temp = &output_data[batch * out_length];

      {
        ANET_RUNTIME_ENSURE_EQ(
            context,
            xa_nn_conv2d_std_per_chan_sym8sxasym8s(
                p_out_temp,
                &input_data[batch * input_height * input_width * input_depth],
                const_cast<int8_t*>(filter_data),  // filter_data,
                bias_data, input_height, input_width, input_depth,
                filter_height, filter_width, output_depth, stride_width,
                stride_height, pad_width, pad_height, output_height,
                output_width, input_offset,
                data.reference_op_data.per_channel_output_multiplier,
                data.reference_op_data.per_channel_output_shift, output_offset,
                output_data_format, static_cast<void*>(p_scratch)),
            0);
      }

      ANET_RUNTIME_ENSURE_EQ(context,
                        xa_nn_vec_activation_min_max_8_8(
                            p_out_temp, p_out_temp, output_activation_min,
                            output_activation_max, out_length),
                        0);
    }
  }

  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
