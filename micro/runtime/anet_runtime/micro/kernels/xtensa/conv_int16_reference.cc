#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/conv.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/conv.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus ConvReferenceEvalInt16(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  const auto& params =
      *(reinterpret_cast<AnetRuntimeConvParams*>(node->builtin_data));
  const auto& op_data = *(reinterpret_cast<OpDataConv*>(node->user_data));

  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kConvOutputTensor);
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kConvInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kConvWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 3)
          ? anet_runtime::micro::GetEvalInput(context, node, kConvBiasTensor)
          : nullptr;

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* weights_comp_td =
      micro_context->GetTensorCompressionData(node, kConvWeightsTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kConvBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  if (bias != nullptr && bias->type != kAnetRuntimeInt32 &&
      bias->type != kAnetRuntimeInt64) {
    MicroPrintf("Bias type %s (%d) not supported.",
                AnetRuntimeTypeGetName(bias->type), bias->type);
    return kAnetRuntimeError;
  }
  const bool requires_int32_accum =
      (bias != nullptr && bias->type == kAnetRuntimeInt32) ||
      (bias == nullptr && params.quantized_bias_type == kAnetRuntimeInt32);

  if (requires_int32_accum) {
    reference_integer_ops::ConvPerChannel(
        ConvParamsQuantized(params, op_data),
        op_data.per_channel_output_multiplier, op_data.per_channel_output_shift,
        anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int16_t>(input),
        anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
        anet_runtime::micro::GetTensorData<int8_t>(micro_context, filter,
                                             weights_comp_td,
                                             op_data.weights_scratch_index),
        anet_runtime::micro::GetTensorShape(bias),
        anet_runtime::micro::GetOptionalTensorData<int32_t>(
            micro_context, bias, bias_comp_td, op_data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
        anet_runtime::micro::GetTensorData<int8_t>(filter),
        anet_runtime::micro::GetTensorShape(bias),
        anet_runtime::micro::GetOptionalTensorData<std::int32_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int16_t>(output));
  } else {
    reference_integer_ops::ConvPerChannel(
        ConvParamsQuantized(params, op_data),
        op_data.per_channel_output_multiplier, op_data.per_channel_output_shift,
        anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int16_t>(input),
        anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
        anet_runtime::micro::GetTensorData<int8_t>(micro_context, filter,
                                             weights_comp_td,
                                             op_data.weights_scratch_index),
        anet_runtime::micro::GetTensorShape(bias),
        anet_runtime::micro::GetOptionalTensorData<int64_t>(
            micro_context, bias, bias_comp_td, op_data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
        anet_runtime::micro::GetTensorData<int8_t>(filter),
        anet_runtime::micro::GetTensorShape(bias),
        anet_runtime::micro::GetOptionalTensorData<std::int64_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int16_t>(output));
  }

  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
