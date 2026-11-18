#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
const int kFullyConnectedInputTensor = 0;
const int kFullyConnectedWeightsTensor = 1;
const int kFullyConnectedBiasTensor = 2;
const int kFullyConnectedOutputTensor = 0;

FullyConnectedParams FullyConnectedParamsQuantized(
    const OpDataFullyConnected& op_data) {
  FullyConnectedParams op_params;
  op_params.input_offset = -op_data.input_zero_point;
  op_params.weights_offset = -op_data.filter_zero_point;
  op_params.output_offset = op_data.output_zero_point;
  op_params.output_multiplier = op_data.output_multiplier;
  op_params.output_shift = op_data.output_shift;
  op_params.quantized_activation_min = op_data.output_activation_min;
  op_params.quantized_activation_max = op_data.output_activation_max;
  return op_params;
}

FullyConnectedParams FullyConnectedParamsFloat(
    AnetRuntimeFusedActivation activation) {
  FullyConnectedParams op_params;
  CalculateActivationRange(activation, &op_params.float_activation_min,
                           &op_params.float_activation_max);
  return op_params;
}

AnetRuntimeStatus CheckFullyConnectedShapes(AnetRuntimeContext* context,
                                            const AnetRuntimeTensor* input,
                                            const AnetRuntimeTensor* filter,
                                            const AnetRuntimeTensor* bias,
                                            const AnetRuntimeTensor* output) {
  const int filter_rank = NumDimensions(filter);
  const int output_rank = NumDimensions(output);
  ANET_RUNTIME_ENSURE(context, filter_rank >= 2);
  ANET_RUNTIME_ENSURE(context, output_rank >= 1);
  const int64_t output_depth = SizeOfDimension(output, output_rank - 1);
  const int64_t accum_depth = SizeOfDimension(filter, filter_rank - 1);
  ANET_RUNTIME_ENSURE(context,
                      output_depth == SizeOfDimension(filter, filter_rank - 2));
  int64_t batches = 1;
  for (int i = 0; i < output_rank - 1; ++i) {
    batches *= SizeOfDimension(output, i);
  }
  ANET_RUNTIME_ENSURE(context, NumElements(input) == batches * accum_depth);
  if (bias != nullptr) {
    ANET_RUNTIME_ENSURE(context, NumElements(bias) == output_depth);
    if (input->type == kAnetRuntimeFloat32) {
      ANET_RUNTIME_ENSURE_TYPES_EQ(context, bias->type, kAnetRuntimeFloat32);
    } else if (input->type == kAnetRuntimeInt8) {
      ANET_RUNTIME_ENSURE_TYPES_EQ(context, bias->type, kAnetRuntimeInt32);
    } else if (input->type == kAnetRuntimeInt16) {
      ANET_RUNTIME_ENSURE(context, bias->type == kAnetRuntimeInt32 ||
                                       bias->type == kAnetRuntimeInt64);
    }
  }
  if (filter->quantization.type == kAnetRuntimeAffineQuantization &&
      filter->quantization.params != nullptr) {
    const auto* affine_quantization =
        static_cast<const AnetRuntimeAffineQuantization*>(
            filter->quantization.params);
    if (affine_quantization->scale != nullptr &&
        affine_quantization->scale->size > 1) {
      ANET_RUNTIME_ENSURE(context,
                          affine_quantization->scale->size == output_depth);
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CalculateOpDataFullyConnected(
    AnetRuntimeContext* context, AnetRuntimeFusedActivation activation,
    AnetRuntimeType data_type, const AnetRuntimeTensor* input, const AnetRuntimeTensor* filter,
    const AnetRuntimeTensor* bias, AnetRuntimeTensor* output,
    OpDataFullyConnected* data) {
#ifndef HEXAGON
  data->is_per_channel = false;
#endif

  if (data_type == kAnetRuntimeFloat32) {
    return kAnetRuntimeOk;
  }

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
// Hexagon currently does not support per-channel fully connected, and the
// existing hexagon support library is intolerant of data members being added to
// OpDataFullyConnected. As such, we have to be careful not to reference newer
// data members. This is why we use a local variable is_per_channel in common
// code, and only reference the data->is_per_channel in non-HEXAGON code.
#ifdef HEXAGON
    ANET_RUNTIME_ENSURE_MSG(
        context, !is_per_channel,
        "FullyConnected per-channel quantization not yet supported on Hexagon. "
        "Please set converter._experimental_disable_per_channel_quantization_"
        "for_dense_layers = True.");
#else
    data->is_per_channel = is_per_channel;
    const auto* affine_quantization =
        reinterpret_cast<AnetRuntimeAffineQuantization*>(
            filter->quantization.params);
    const int per_channel_quantization_size = affine_quantization->scale->size;

    //  Currently only Int8/Int16 are supported for per channel quantization.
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
#endif
  } else {
    double real_multiplier = 0.0;
    ANET_RUNTIME_ENSURE_STATUS(GetQuantizedConvolutionMultipler(
        context, input, filter, bias, output, &real_multiplier));
    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(
        real_multiplier, &data->output_multiplier, &data->output_shift));
  }

  // Filter weights will always be symmetric quantized since we only support
  // int8 quantization. See
  // removed-link for additional
  // context.
  ANET_RUNTIME_DCHECK(filter->params.zero_point == 0);

  data->input_zero_point = input->params.zero_point;
  data->filter_zero_point = filter->params.zero_point;
  data->output_zero_point = output->params.zero_point;

  return CalculateActivationRangeQuantized(context, activation, output,
                                           &data->output_activation_min,
                                           &data->output_activation_max);
}

}  // namespace micro

const int kFullyConnectedInputTensor = 0;
const int kFullyConnectedWeightsTensor = 1;
const int kFullyConnectedBiasTensor = 2;
const int kFullyConnectedOutputTensor = 0;

}  // namespace anet_runtime
