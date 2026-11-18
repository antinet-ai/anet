#include "anet_runtime/micro/kernels/conv.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/conv.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/conv.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_conv.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kConvInputTensor);

  const auto& params =
      *(reinterpret_cast<AnetRuntimeConvParams*>(node->builtin_data));
  const auto& op_data = *(reinterpret_cast<XtensaConvOpData*>(node->user_data));

  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kConvOutputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kConvWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      anet_runtime::micro::GetEvalInput(context, node, kConvBiasTensor);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

      MicroContext* micro_context = GetMicroContext(context);

      const CompressionTensorData* weights_comp_td =
          micro_context->GetTensorCompressionData(node, kConvWeightsTensor);
      const CompressionTensorData* bias_comp_td =
          micro_context->GetTensorCompressionData(node, kConvBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::reference_ops::Conv(
          ConvParamsFloat(params, op_data.reference_op_data),
          anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<float>(
              micro_context, filter, weights_comp_td,
              op_data.reference_op_data.weights_scratch_index),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<float>(
              micro_context, bias, bias_comp_td,
              op_data.reference_op_data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<float>(filter),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<float>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output), RuntimeShape(), nullptr);
      break;
    }
    case kAnetRuntimeInt8: {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      if (params.dilation_width_factor == 1 &&
          params.dilation_height_factor == 1) {
        return ConvEvalHifiInt8(context, node, params, op_data, input, filter,
                                bias, output);
      } else {
        return ConvReferenceEvalInt8(context, node);
      }
#elif defined(VISION_P6)
      // At this time the optimized implementation is failing the unit tests in
      // ways that are not entirely clear why. For now, we have identified some
      // of the problem cases and are manually inserting a reference fallback.
      // See http://b/270720625 for more details.
      if (op_data.is_per_channel_quantized ||
          input->dims->data[1] != input->dims->data[2]) {
        return ConvReferenceEvalInt8(context, node);
      } else {
        return ConvEvalVision(context, node, params, op_data, input, filter,
                              bias, output);
      }
#else
      return ConvReferenceEvalInt8(context, node);
#endif
    }
    case kAnetRuntimeInt16: {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      // Note that int32 bias is not widely supported and might be risky (e.g.
      // http://b/262003750). As such, while we have a fallback to the reference
      // implementation, production use-cases should only have int64 bias.
      const bool requires_int32_accum =
          (bias != nullptr && bias->type == kAnetRuntimeInt32) ||
          (bias == nullptr && params.quantized_bias_type == kAnetRuntimeInt32);
      if (requires_int32_accum) {
        return ConvReferenceEvalInt16(context, node);
      } else {
        return ConvEvalHifiInt16(context, node, params, op_data, input, filter,
                                 bias, output);
      }
#else
      return ConvReferenceEvalInt16(context, node);
#endif
    }
    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_CONV_2D() {
  return anet_runtime::micro::RegisterOp(ConvInitXtensa, ConvPrepareXtensa, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
