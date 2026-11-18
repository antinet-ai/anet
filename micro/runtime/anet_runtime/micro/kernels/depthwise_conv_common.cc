#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/depthwise_conv.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/depthwiseconv_float.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/depthwise_conv.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
const int kDepthwiseConvInputTensor = 0;
const int kDepthwiseConvWeightsTensor = 1;
const int kDepthwiseConvBiasTensor = 2;
const int kDepthwiseConvOutputTensor = 0;

// DepthwiseConv is quantized along dimension 3:
// removed-link
const int kDepthwiseConvQuantizedDimension = 3;

// Returns a DepthwiseParams struct with all the parameters needed for a
// float computation.
DepthwiseParams DepthwiseConvParamsFloat(
    const AnetRuntimeDepthwiseConvParams& params, const OpDataConv& data) {
  DepthwiseParams op_params;
  CalculateActivationRange(params.activation, &op_params.float_activation_min,
                           &op_params.float_activation_max);
  op_params.padding_type = anet_runtime::micro::RuntimePaddingType(params.padding);
  op_params.padding_values.width = data.padding.width;
  op_params.padding_values.height = data.padding.height;
  op_params.stride_width = params.stride_width;
  op_params.stride_height = params.stride_height;
  op_params.dilation_width_factor = params.dilation_width_factor;
  op_params.dilation_height_factor = params.dilation_height_factor;
  op_params.depth_multiplier = params.depth_multiplier;
  return op_params;
}

// Returns a DepthwiseParams struct with all the parameters needed for a
// quantized computation.
DepthwiseParams DepthwiseConvParamsQuantized(
    const AnetRuntimeDepthwiseConvParams& params, const OpDataConv& data) {
  DepthwiseParams op_params;
  op_params.input_offset = -data.input_zero_point;
  op_params.weights_offset = -data.filter_zero_point;
  op_params.output_offset = data.output_zero_point;
  op_params.output_multiplier = data.output_multiplier;
  op_params.output_shift = -data.output_shift;
  op_params.padding_type = anet_runtime::micro::RuntimePaddingType(params.padding);
  op_params.padding_values.height = data.padding.height;
  op_params.padding_values.width = data.padding.width;
  op_params.stride_height = params.stride_height;
  op_params.stride_width = params.stride_width;
  op_params.dilation_height_factor = params.dilation_height_factor;
  op_params.dilation_width_factor = params.dilation_width_factor;
  op_params.depth_multiplier = params.depth_multiplier;
  op_params.quantized_activation_min = data.output_activation_min;
  op_params.quantized_activation_max = data.output_activation_max;
  return op_params;
}

AnetRuntimeStatus EnsureDepthwiseConvRanks(AnetRuntimeContext* context,
                                           const AnetRuntimeTensor* input,
                                           const AnetRuntimeTensor* filter,
                                           const AnetRuntimeTensor* output) {
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 4);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(filter), 4);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 4);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CalculateOpDataDepthwiseConv(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    const AnetRuntimeDepthwiseConvParams& params, int width, int height,
    int filter_width, int filter_height, int out_width, int out_height,
    const AnetRuntimeType data_type, OpDataConv* data) {
  bool has_bias = node->inputs->size == 3;
  // Check number of inputs/outputs
  ANET_RUNTIME_ENSURE(context, has_bias || node->inputs->size == 2);
  ANET_RUNTIME_ENSURE_EQ(context, node->outputs->size, 1);

  // Matching GetWindowedOutputSize in reference framework.
  auto padding = params.padding;
  ANET_RUNTIME_ENSURE_STATUS(ComputePaddingHeightWidthChecked(
      params.stride_height, params.stride_width, params.dilation_height_factor,
      params.dilation_width_factor, height, width, filter_height, filter_width,
      padding, &out_height, &out_width, &data->padding));

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kConvInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter =
      micro_context->AllocateTempInputTensor(node, kConvWeightsTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);
  AnetRuntimeTensor* bias =
      micro_context->AllocateTempInputTensor(node, kConvBiasTensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kConvOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  // The optimized kernels walk the input, filter and output by these shapes
  // without bounds checks, so any disagreement would read or write past a
  // tensor (specs/0070, HRD-6).
  ANET_RUNTIME_ENSURE_STATUS(
      EnsureDepthwiseConvRanks(context, input, filter, output));
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(input, 0),
                         SizeOfDimension(output, 0));
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(filter, 0), 1);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(filter, 1), filter_height);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(filter, 2), filter_width);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(input, 1), height);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(input, 2), width);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(output, 1), out_height);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(output, 2), out_width);
  const int input_channels = SizeOfDimension(input, 3);
  const int output_channels_in_shape = SizeOfDimension(output, 3);
  ANET_RUNTIME_ENSURE(context, input_channels > 0);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(filter, 3),
                         output_channels_in_shape);
  ANET_RUNTIME_ENSURE_EQ(context, output_channels_in_shape % input_channels, 0);
  // Evaluation walks output channel input_channel * depth_multiplier + m for
  // every m below the multiplier from the parameters.
  ANET_RUNTIME_ENSURE_EQ(context, params.depth_multiplier,
                         output_channels_in_shape / input_channels);
  if (bias != nullptr) {
    ANET_RUNTIME_ENSURE_EQ(context, NumElements(bias),
                           output_channels_in_shape);
  }

  // Note that quantized inference requires that all tensors have their
  // parameters set. This is usually done during quantized training.
  if (data_type != kAnetRuntimeFloat32) {
    int output_channels = filter->dims->data[kDepthwiseConvQuantizedDimension];

    ANET_RUNTIME_ENSURE_STATUS(PopulateConvolutionQuantizationParams(
        context, input, filter, bias, output, params.activation,
        &data->output_multiplier, &data->output_shift,
        &data->output_activation_min, &data->output_activation_max,
        data->per_channel_output_multiplier, data->per_channel_output_shift,
        output_channels));
  }

  data->input_zero_point = input->params.zero_point;
  data->filter_zero_point = filter->params.zero_point;
  data->output_zero_point = output->params.zero_point;

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  if (has_bias) {
    micro_context->DeallocateTempAnetRuntimeTensor(bias);
  }
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus DepthwiseConvPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  OpDataConv* data = static_cast<OpDataConv*>(node->user_data);
  const auto& params =
      *(static_cast<const AnetRuntimeDepthwiseConvParams*>(node->builtin_data));
  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kDepthwiseConvOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kDepthwiseConvInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter =
      micro_context->AllocateTempInputTensor(node, kDepthwiseConvWeightsTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);
  ANET_RUNTIME_ENSURE_STATUS(
      EnsureDepthwiseConvRanks(context, input, filter, output));

  const int input_width = input->dims->data[2];
  const int input_height = input->dims->data[1];
  const int filter_width = filter->dims->data[2];
  const int filter_height = filter->dims->data[1];
  const int output_width = output->dims->data[2];
  const int output_height = output->dims->data[1];

  // Dynamically allocate per-channel quantization parameters.
  const int num_channels = filter->dims->data[kDepthwiseConvQuantizedDimension];
  data->per_channel_output_multiplier =
      static_cast<int32_t*>(context->AllocatePersistentBuffer(
          context, num_channels * sizeof(int32_t)));
  data->per_channel_output_shift =
      static_cast<int32_t*>(context->AllocatePersistentBuffer(
          context, num_channels * sizeof(int32_t)));

  // All per-channel quantized tensors need valid zero point and scale arrays.
  if (input->type == kAnetRuntimeInt8) {
    ANET_RUNTIME_ENSURE_EQ(context, filter->quantization.type,
                      kAnetRuntimeAffineQuantization);

    const auto* affine_quantization =
        static_cast<AnetRuntimeAffineQuantization*>(filter->quantization.params);
    ANET_RUNTIME_DCHECK(affine_quantization != nullptr);
    ANET_RUNTIME_DCHECK(affine_quantization->scale != nullptr);
    ANET_RUNTIME_DCHECK(affine_quantization->zero_point != nullptr);

    ANET_RUNTIME_ENSURE(
        context, affine_quantization->scale->size == 1 ||
                     affine_quantization->scale->size ==
                         filter->dims->data[kDepthwiseConvQuantizedDimension]);

    ANET_RUNTIME_ENSURE_EQ(context, affine_quantization->scale->size,
                      affine_quantization->zero_point->size);
  }

  ANET_RUNTIME_ENSURE_MSG(
      context,
      input->type == filter->type ||
          (input->type == kAnetRuntimeInt8 &&
           (filter->type == kAnetRuntimeInt4 || filter->type == kAnetRuntimeInt8)) ||
          (input->type == kAnetRuntimeInt16 && filter->type == kAnetRuntimeInt8),
      "Hybrid models are not supported on Antinet micro runtime.");

  if (filter->type == kAnetRuntimeInt4) {
    int filter_size =
        RuntimeShape(filter->dims->size,
                     reinterpret_cast<const int32_t*>(filter->dims->data))
            .FlatSize();
    ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, filter_size, &data->filter_buffer_index));
  }

  ANET_RUNTIME_ENSURE_STATUS(CalculateOpDataDepthwiseConv(
      context, node, params, input_width, input_height, filter_width,
      filter_height, output_width, output_height, input->type, data));

  // Evaluation accumulates int16 input in 64 bits and rescales with the 64-bit
  // MultiplyByQuantizedMultiplier.
  if (input->type == kAnetRuntimeInt16) {
    for (int channel = 0; channel < num_channels; ++channel) {
      ANET_RUNTIME_ENSURE(context,
                          data->per_channel_output_shift[channel] <=
                              kMaxInt64MultiplyByQuantizedMultiplierShift);
    }
  }

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  // Compression scratch buffers.
  // These will only be allocated if the tensor is compressed.
  if (micro_context->IsTensorCompressed(node, kDepthwiseConvWeightsTensor) &&
      filter->type == kAnetRuntimeInt4) {
    MicroPrintf("Compression not supported with INT4 tensors");
    return kAnetRuntimeError;
  }
  data->weights_scratch_index =
      micro_context->AllocateDecompressionScratchBuffer(
          node, kDepthwiseConvWeightsTensor);
  data->bias_scratch_index = micro_context->AllocateDecompressionScratchBuffer(
      node, kDepthwiseConvBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);

  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
