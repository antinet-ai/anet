#include <limits>

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/quantize.h"
#include "anet_runtime/micro/kernels/internal/reference/requantize.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/quantize.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus PrepareQuantizeReference(AnetRuntimeContext* context,
                                      AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  auto* data = static_cast<OpDataQuantizeReference*>(node->user_data);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE(context, NumElements(input) == NumElements(output));

  // TODO(b/128934713): Add support for fixed-point per-channel quantization.
  // Currently this only support affine per-layer quantization.
  ANET_RUNTIME_ENSURE_EQ(context, output->quantization.type,
                    kAnetRuntimeAffineQuantization);
  const auto* affine_quantization =
      reinterpret_cast<AnetRuntimeAffineQuantization*>(output->quantization.params);
  ANET_RUNTIME_ENSURE(context, affine_quantization);
  ANET_RUNTIME_ENSURE(context, affine_quantization->scale);
  ANET_RUNTIME_ENSURE(context, affine_quantization->scale->size == 1);

  ANET_RUNTIME_ENSURE(
      context, input->type == kAnetRuntimeFloat32 || input->type == kAnetRuntimeInt32 ||
                   input->type == kAnetRuntimeInt16 || input->type == kAnetRuntimeInt8 ||
                   input->type == kAnetRuntimeUInt8);
  ANET_RUNTIME_ENSURE(context, output->type == kAnetRuntimeInt8 ||
                              output->type == kAnetRuntimeInt16 ||
                              output->type == kAnetRuntimeInt32 ||
                              output->type == kAnetRuntimeUInt8);

  if ((input->type == kAnetRuntimeInt16 && output->type == kAnetRuntimeInt8) ||
      (input->type == kAnetRuntimeInt8 && output->type == kAnetRuntimeInt8) ||
      (input->type == kAnetRuntimeInt8 && output->type == kAnetRuntimeUInt8) ||
      (input->type == kAnetRuntimeUInt8 && output->type == kAnetRuntimeInt8) ||
      (input->type == kAnetRuntimeInt8 && output->type == kAnetRuntimeInt16) ||
      (input->type == kAnetRuntimeInt8 && output->type == kAnetRuntimeInt32) ||
      (input->type == kAnetRuntimeInt16 && output->type == kAnetRuntimeInt16) ||
      (input->type == kAnetRuntimeInt16 && output->type == kAnetRuntimeInt32) ||
      (input->type == kAnetRuntimeInt32 && output->type == kAnetRuntimeInt8) ||
      (input->type == kAnetRuntimeInt32 && output->type == kAnetRuntimeInt16)) {
    double effective_scale = static_cast<double>(input->params.scale) /
                             static_cast<double>(output->params.scale);

    ANET_RUNTIME_ENSURE_STATUS(
        QuantizeMultiplier(effective_scale, &data->requantize_output_multiplier,
                           &data->requantize_output_shift));
  }

  data->quantization_params.zero_point = output->params.zero_point;
  data->quantization_params.scale = static_cast<double>(output->params.scale);

  data->input_zero_point = input->params.zero_point;

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalQuantizeReference(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  auto* data = static_cast<OpDataQuantizeReference*>(node->user_data);

  const AnetRuntimeEvalTensor* input = anet_runtime::micro::GetEvalInput(context, node, 0);
  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, 0);

  if (input->type == kAnetRuntimeFloat32) {
    switch (output->type) {
      case kAnetRuntimeInt8:
        reference_ops::AffineQuantize(
            data->quantization_params, anet_runtime::micro::GetTensorShape(input),
            anet_runtime::micro::GetTensorData<float>(input),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int8_t>(output));
        break;
      case kAnetRuntimeInt16:
        reference_ops::AffineQuantize(
            data->quantization_params, anet_runtime::micro::GetTensorShape(input),
            anet_runtime::micro::GetTensorData<float>(input),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int16_t>(output));
        return kAnetRuntimeOk;
      default:
        MicroPrintf("Input %s, output %s not supported.",
                    AnetRuntimeTypeGetName(input->type),
                    AnetRuntimeTypeGetName(output->type));
        return kAnetRuntimeError;
    }
  } else if (input->type == kAnetRuntimeInt32) {
    size_t size = ElementCount(*input->dims);
    switch (output->type) {
      case kAnetRuntimeInt8:
        reference_ops::Requantize(
            anet_runtime::micro::GetTensorData<int32_t>(input), size,
            data->requantize_output_multiplier, data->requantize_output_shift,
            data->input_zero_point, data->quantization_params.zero_point,
            anet_runtime::micro::GetTensorData<int8_t>(output));
        break;
      case kAnetRuntimeInt16:
        reference_ops::Requantize(
            anet_runtime::micro::GetTensorData<int32_t>(input), size,
            data->requantize_output_multiplier, data->requantize_output_shift,
            data->input_zero_point, data->quantization_params.zero_point,
            anet_runtime::micro::GetTensorData<int16_t>(output));
        break;
      default:
        MicroPrintf("Input %s, output %s not supported.",
                    AnetRuntimeTypeGetName(input->type),
                    AnetRuntimeTypeGetName(output->type));
        return kAnetRuntimeError;
    }
  } else if (input->type == kAnetRuntimeInt16) {
    size_t size = ElementCount(*input->dims);
    switch (output->type) {
      case kAnetRuntimeInt8:
        reference_ops::Requantize(
            anet_runtime::micro::GetTensorData<int16_t>(input), size,
            data->requantize_output_multiplier, data->requantize_output_shift,
            data->input_zero_point, data->quantization_params.zero_point,
            anet_runtime::micro::GetTensorData<int8_t>(output));
        break;
      case kAnetRuntimeInt16:
        reference_ops::Requantize(
            anet_runtime::micro::GetTensorData<int16_t>(input), size,
            data->requantize_output_multiplier, data->requantize_output_shift,
            data->input_zero_point, data->quantization_params.zero_point,
            anet_runtime::micro::GetTensorData<int16_t>(output));
        return kAnetRuntimeOk;
      case kAnetRuntimeInt32:
        reference_ops::Requantize(
            anet_runtime::micro::GetTensorData<int16_t>(input), size,
            data->requantize_output_multiplier, data->requantize_output_shift,
            data->input_zero_point, data->quantization_params.zero_point,
            anet_runtime::micro::GetTensorData<int32_t>(output));
        return kAnetRuntimeOk;
      default:
        MicroPrintf("Input %s, output %s not supported.",
                    AnetRuntimeTypeGetName(input->type),
                    AnetRuntimeTypeGetName(output->type));
        return kAnetRuntimeError;
    }
  } else if (input->type == kAnetRuntimeInt8) {
    // Int8 to Int8 requantization, required if the input and output tensors
    // have different scales and/or zero points.
    size_t size = ElementCount(*input->dims);
    switch (output->type) {
      case kAnetRuntimeInt8:
        reference_ops::Requantize(
            anet_runtime::micro::GetTensorData<int8_t>(input), size,
            data->requantize_output_multiplier, data->requantize_output_shift,
            data->input_zero_point, data->quantization_params.zero_point,
            anet_runtime::micro::GetTensorData<int8_t>(output));
        break;
      case kAnetRuntimeUInt8:
        reference_ops::Requantize(
            anet_runtime::micro::GetTensorData<int8_t>(input), size,
            data->requantize_output_multiplier, data->requantize_output_shift,
            data->input_zero_point, data->quantization_params.zero_point,
            anet_runtime::micro::GetTensorData<uint8_t>(output));
        break;
      case kAnetRuntimeInt16:
        reference_ops::Requantize(
            anet_runtime::micro::GetTensorData<int8_t>(input), size,
            data->requantize_output_multiplier, data->requantize_output_shift,
            data->input_zero_point, data->quantization_params.zero_point,
            anet_runtime::micro::GetTensorData<int16_t>(output));
        break;
      case kAnetRuntimeInt32:
        reference_ops::Requantize(
            anet_runtime::micro::GetTensorData<int8_t>(input), size,
            data->requantize_output_multiplier, data->requantize_output_shift,
            data->input_zero_point, data->quantization_params.zero_point,
            anet_runtime::micro::GetTensorData<int32_t>(output));
        break;
      default:
        MicroPrintf("Input %s, output %s not supported.",
                    AnetRuntimeTypeGetName(input->type),
                    AnetRuntimeTypeGetName(output->type));
        return kAnetRuntimeError;
    }
  } else if (input->type == kAnetRuntimeUInt8) {
    size_t size = ElementCount(*input->dims);
    switch (output->type) {
      case kAnetRuntimeInt8:
        reference_ops::Requantize(
            anet_runtime::micro::GetTensorData<uint8_t>(input), size,
            data->requantize_output_multiplier, data->requantize_output_shift,
            data->input_zero_point, data->quantization_params.zero_point,
            anet_runtime::micro::GetTensorData<int8_t>(output));
        break;
      default:
        MicroPrintf("Input %s, output %s not supported.",
                    AnetRuntimeTypeGetName(input->type),
                    AnetRuntimeTypeGetName(output->type));
        return kAnetRuntimeError;
    }
  } else {
    MicroPrintf("Input %s, output %s not supported.",
                AnetRuntimeTypeGetName(input->type),
                AnetRuntimeTypeGetName(output->type));
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
