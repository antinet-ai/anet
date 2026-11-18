#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/conv.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
const int kConvInputTensor = 0;
const int kConvWeightsTensor = 1;
const int kConvBiasTensor = 2;
const int kConvOutputTensor = 0;

// Conv is quantized along dimension 0:
// removed-link
const int kConvQuantizedDimension = 0;

// Returns a ConvParams struct with all the parameters needed for a
// float computation.
ConvParams ConvParamsFloat(const AnetRuntimeConvParams& params,
                           const OpDataConv& data) {
  ConvParams op_params;
  CalculateActivationRange(params.activation, &op_params.float_activation_min,
                           &op_params.float_activation_max);
  op_params.padding_type = anet_runtime::micro::RuntimePaddingType(params.padding);
  op_params.padding_values.width = data.padding.width;
  op_params.padding_values.height = data.padding.height;
  op_params.stride_width = params.stride_width;
  op_params.stride_height = params.stride_height;
  op_params.dilation_width_factor = params.dilation_width_factor;
  op_params.dilation_height_factor = params.dilation_height_factor;
  return op_params;
}

// Returns a ConvParams struct with all the parameters needed for a
// quantized computation.
ConvParams ConvParamsQuantized(const AnetRuntimeConvParams& params,
                               const OpDataConv& data) {
  ConvParams op_params;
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
  op_params.quantized_activation_min = data.output_activation_min;
  op_params.quantized_activation_max = data.output_activation_max;
  return op_params;
}

void* ConvInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataConv));
}

AnetRuntimeStatus CalculateOpDataConv(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                 const AnetRuntimeConvParams& params, int width,
                                 int height, int filter_width,
                                 int filter_height, int out_width,
                                 int out_height, const AnetRuntimeType data_type,
                                 OpDataConv* data) {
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

  // Note that quantized inference requires that all tensors have their
  // parameters set. This is usually done during quantized training.
  if (data_type != kAnetRuntimeFloat32) {
    int output_channels = filter->dims->data[kConvQuantizedDimension];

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

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  if (bias != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(bias);
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus ConvPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  OpDataConv* data = static_cast<OpDataConv*>(node->user_data);
  const auto& params =
      *(static_cast<const AnetRuntimeConvParams*>(node->builtin_data));
  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kConvOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kConvInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter =
      micro_context->AllocateTempInputTensor(node, kConvWeightsTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_MSG(
      context,
      (input->type == kAnetRuntimeFloat32 && filter->type == kAnetRuntimeFloat32) ||
          (input->type == kAnetRuntimeInt16 && filter->type == kAnetRuntimeInt8) ||
          (input->type == kAnetRuntimeInt8 &&
           (filter->type == kAnetRuntimeInt4 || filter->type == kAnetRuntimeInt8)),
      "Hybrid models are not supported on Antinet micro runtime.");

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 4);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(filter), 4);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 4);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(input, 0),
                         SizeOfDimension(output, 0));
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(filter, 0),
                         SizeOfDimension(output, 3));
  ANET_RUNTIME_ENSURE(context, SizeOfDimension(filter, 3) > 0);
  ANET_RUNTIME_ENSURE_EQ(
      context, SizeOfDimension(input, 3) % SizeOfDimension(filter, 3), 0);
  const int groups = SizeOfDimension(input, 3) / SizeOfDimension(filter, 3);
  ANET_RUNTIME_ENSURE(context, groups > 0);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(output, 3) % groups, 0);
  AnetRuntimeTensor* bias =
      micro_context->AllocateTempInputTensor(node, kConvBiasTensor);
  if (bias != nullptr) {
    ANET_RUNTIME_ENSURE(context,
                        NumElements(bias) == SizeOfDimension(output, 3));
  }

  const int input_width = input->dims->data[2];
  const int input_height = input->dims->data[1];
  const int filter_width = filter->dims->data[2];
  const int filter_height = filter->dims->data[1];
  const int output_width = output->dims->data[2];
  const int output_height = output->dims->data[1];

  // Dynamically allocate per-channel quantization parameters.
  const int num_channels = filter->dims->data[kConvQuantizedDimension];
  data->per_channel_output_multiplier =
      static_cast<int32_t*>(context->AllocatePersistentBuffer(
          context, num_channels * sizeof(int32_t)));
  data->per_channel_output_shift =
      static_cast<int32_t*>(context->AllocatePersistentBuffer(
          context, num_channels * sizeof(int32_t)));

  // All per-channel quantized tensors need valid zero point and scale arrays.
  if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_EQ(context, filter->quantization.type,
                      kAnetRuntimeAffineQuantization);

    const auto* affine_quantization =
        static_cast<AnetRuntimeAffineQuantization*>(filter->quantization.params);
    ANET_RUNTIME_DCHECK(affine_quantization != nullptr);
    ANET_RUNTIME_DCHECK(affine_quantization->scale != nullptr);
    ANET_RUNTIME_DCHECK(affine_quantization->zero_point != nullptr);

    ANET_RUNTIME_ENSURE(context,
                   affine_quantization->scale->size == 1 ||
                       affine_quantization->scale->size ==
                           filter->dims->data[kConvQuantizedDimension]);
  }

  ANET_RUNTIME_ENSURE_STATUS(CalculateOpDataConv(
      context, node, params, input_width, input_height, filter_width,
      filter_height, output_width, output_height, input->type, data));

  // Evaluation picks the 64-bit accumulator for int16 input unless the bias is
  // int32, and then rescales with the 64-bit MultiplyByQuantizedMultiplier.
  if (input->type == kAnetRuntimeInt16) {
    const bool uses_int32_accumulator =
        (bias != nullptr && bias->type == kAnetRuntimeInt32) ||
        (bias == nullptr && params.quantized_bias_type == kAnetRuntimeInt32);
    if (!uses_int32_accumulator) {
      for (int channel = 0; channel < num_channels; ++channel) {
        ANET_RUNTIME_ENSURE(context,
                            data->per_channel_output_shift[channel] <=
                                kMaxInt64MultiplyByQuantizedMultiplierShift);
      }
    }
  }

  if (filter->type == kAnetRuntimeInt4) {
    int filter_size =
        RuntimeShape(filter->dims->size,
                     reinterpret_cast<const int32_t*>(filter->dims->data))
            .FlatSize();
    context->RequestScratchBufferInArena(context, filter_size,
                                         &data->filter_buffer_index);
  }

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  // Compression scratch buffers.
  // These will only be allocated if the tensor is compressed.
  if (micro_context->IsTensorCompressed(node, kConvWeightsTensor) &&
      filter->type == kAnetRuntimeInt4) {
    MicroPrintf("Compression not supported with INT4 tensors");
    return kAnetRuntimeError;
  }
  data->weights_scratch_index =
      micro_context->AllocateDecompressionScratchBuffer(node,
                                                        kConvWeightsTensor);
  data->bias_scratch_index =
      micro_context->AllocateDecompressionScratchBuffer(node, kConvBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  if (bias != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(bias);
  }
  return kAnetRuntimeOk;
}
}  // namespace micro
}  // namespace anet_runtime
