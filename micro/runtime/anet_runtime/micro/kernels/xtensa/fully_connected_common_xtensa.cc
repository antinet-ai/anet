#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_fully_connected.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
void* XtensaInitFullyConnected(AnetRuntimeContext* context, const char* buffer,
                               size_t length) {
#if !defined(VISION_P6)
  return context->AllocatePersistentBuffer(context,
                                           sizeof(OpDataFullyConnected));
#else
  void* data = context->AllocatePersistentBuffer(
      context, sizeof(XtensaFullyConnectedOpData));
#if !defined(HIFIMINI)
  if (InitXtensaContext()) {
    return nullptr;
  }
#endif
  return data;
#endif  // defined(VISION_P6)
}

AnetRuntimeStatus XtensaCalculateOpDataFullyConnected(
    AnetRuntimeContext* context, AnetRuntimeFusedActivation activation,
    AnetRuntimeType data_type, const AnetRuntimeTensor* input, const AnetRuntimeTensor* filter,
    const AnetRuntimeTensor* bias, AnetRuntimeTensor* output,
    OpDataFullyConnected* data) {
  data->is_per_channel = false;
  if (data_type != kAnetRuntimeFloat32) {
    bool is_per_channel = false;
    if (filter->quantization.type == kAnetRuntimeAffineQuantization &&
        filter->quantization.params != nullptr) {
      const auto* affine_quantization =
          reinterpret_cast<AnetRuntimeAffineQuantization*>(
              filter->quantization.params);
      ANET_RUNTIME_ENSURE(context, affine_quantization);
      ANET_RUNTIME_ENSURE(context, affine_quantization->scale);
      is_per_channel = affine_quantization->scale->size > 1;
    }

    if (is_per_channel) {
      data->is_per_channel = is_per_channel;
      const auto* affine_quantization =
          reinterpret_cast<AnetRuntimeAffineQuantization*>(
              filter->quantization.params);
      const int per_channel_quantization_size =
          affine_quantization->scale->size;

      // Currently only Int8/Int16 are supported for per channel quantization.
      ANET_RUNTIME_ENSURE(
          context,
          (input->type == kAnetRuntimeInt8 && filter->type != kAnetRuntimeInt4) ||
              (input->type == kAnetRuntimeInt16 && filter->type != kAnetRuntimeInt4));

      ANET_RUNTIME_ENSURE_EQ(context, affine_quantization->scale->size,
                        per_channel_quantization_size);

      ANET_RUNTIME_ENSURE_EQ(
          context, per_channel_quantization_size,
          filter->dims->data[affine_quantization->quantized_dimension]);

      data->per_channel_output_multiplier =
          static_cast<int32_t*>(context->AllocatePersistentBuffer(
              context, per_channel_quantization_size * sizeof(int32_t)));
      data->per_channel_output_shift =
          static_cast<int32_t*>(context->AllocatePersistentBuffer(
              context, per_channel_quantization_size * sizeof(int32_t)));

      // Populate multiplier and shift using affine quantization.
      const float input_scale = input->params.scale;
      const float output_scale = output->params.scale;
      const float* filter_scales = affine_quantization->scale->data;

      // Per-channel quantization requires symmetric filter weights
      // (zero_point == 0). Per-tensor quantization allows asymmetric filter
      // weights (e.g., activations * activations FC in Transformer networks).
      ANET_RUNTIME_DCHECK(filter->params.zero_point == 0);

      for (int i = 0; i < per_channel_quantization_size; ++i) {
        const float scale = filter_scales[i];
        const double filter_scale = static_cast<double>(scale);
        const double effective_output_scale = static_cast<double>(input_scale) *
                                              filter_scale /
                                              static_cast<double>(output_scale);
        int32_t significand;
        int channel_shift;
        ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(
            effective_output_scale, &significand, &channel_shift));
        data->per_channel_output_multiplier[i] = significand;
        data->per_channel_output_shift[i] = channel_shift;
      }
    } else {
      double real_multiplier = 0.0;
      ANET_RUNTIME_ENSURE_STATUS(GetQuantizedConvolutionMultipler(
          context, input, filter, bias, output, &real_multiplier));
#if defined(HIFIMINI)
      if (input->type == kAnetRuntimeInt8) {
        ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierForInt24(
            real_multiplier, &data->output_multiplier, &data->output_shift));
      } else {
        ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(
            real_multiplier, &data->output_multiplier, &data->output_shift));
      }
#else
      ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(
          real_multiplier, &data->output_multiplier, &data->output_shift));
#endif
    }

    data->input_zero_point = input->params.zero_point;
    data->filter_zero_point = filter->params.zero_point;
    data->output_zero_point = output->params.zero_point;

    return CalculateActivationRangeQuantized(context, activation, output,
                                             &data->output_activation_min,
                                             &data->output_activation_max);
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus XtensaPrepareFullyConnected(AnetRuntimeContext* context,
                                         AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  auto* data = static_cast<OpDataFullyConnected*>(node->user_data);
  const auto params =
      static_cast<const AnetRuntimeFullyConnectedParams*>(node->builtin_data);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter = micro_context->AllocateTempInputTensor(
      node, kFullyConnectedWeightsTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);
  AnetRuntimeTensor* bias =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedBiasTensor);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(
      node, kFullyConnectedOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);

  if (filter->type == kAnetRuntimeInt4) {
#if defined(HIFI5) || defined(HIFI_IQ)
    const AnetRuntimeEvalTensor* filter_eval = anet_runtime::micro::GetEvalInput(
        context, node, kFullyConnectedWeightsTensor);
    const RuntimeShape& filter_shape =
        anet_runtime::micro::GetTensorShape(filter_eval);
    const int filter_dim_count = filter_shape.DimensionsCount();
    const int accum_depth = filter_shape.Dims(filter_dim_count - 1);
    const int align_width = 16;
    int filter_size = align_width + accum_depth;
    context->RequestScratchBufferInArena(context, filter_size,
                                         &data->filter_buffer_index);
#else
    int filter_size =
        RuntimeShape(filter->dims->size,
                     reinterpret_cast<const int32_t*>(filter->dims->data))
            .FlatSize();
    context->RequestScratchBufferInArena(context, filter_size,
                                         &data->filter_buffer_index);
#endif
  }

  ANET_RUNTIME_DCHECK_GE(GetTensorShape(output).DimensionsCount(), 1);

  ANET_RUNTIME_ENSURE_OK(context, XtensaCalculateOpDataFullyConnected(
                                 context, params->activation, input->type,
                                 input, filter, bias, output, data));

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  // Compression scratch buffers.
  // These will only be allocated if the tensor is compressed.
  if (micro_context->IsTensorCompressed(node, kFullyConnectedWeightsTensor) &&
      filter->type == kAnetRuntimeInt4) {
    MicroPrintf("Compression not supported with INT4 tensors");
    return kAnetRuntimeError;
  }
  data->weights_scratch_index =
      micro_context->AllocateDecompressionScratchBuffer(
          node, kFullyConnectedWeightsTensor);
  data->bias_scratch_index = micro_context->AllocateDecompressionScratchBuffer(
      node, kFullyConnectedBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  if (bias != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(bias);
  }
  micro_context->DeallocateTempAnetRuntimeTensor(output);
#if defined(VISION_P6)
  // P6 does not support per-channel quantization.
  ANET_RUNTIME_ENSURE(context, !data->is_per_channel);
  ANET_RUNTIME_ENSURE_OK(context, FullyConnectedPrepareVision(context, node));
#endif  // defined(VISION_P6)

  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
