#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_conv.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus EvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFIMINI)
  return ConvReferenceEvalInt8(context, node);
#else
  const auto& op_data = *(reinterpret_cast<XtensaConvOpData*>(node->user_data));
  const auto& params =
      *(reinterpret_cast<AnetRuntimeConvParams*>(node->builtin_data));

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kConvInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kConvOutputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kConvWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      anet_runtime::micro::GetEvalInput(context, node, kConvBiasTensor);

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
  return ConvEvalHifiInt8(context, node, params, op_data, input, filter, bias,
                          output);
#elif defined(VISION_P6)
  return ConvEvalVision(context, node, params, op_data, input, filter, bias,
                        output);
#endif

#endif  // defined(HIFIMINI)
}

AnetRuntimeStatus EvalInt16(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
  const auto& op_data = *(reinterpret_cast<XtensaConvOpData*>(node->user_data));
  const auto& params =
      *(reinterpret_cast<AnetRuntimeConvParams*>(node->builtin_data));

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kConvInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kConvOutputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kConvWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      anet_runtime::micro::GetEvalInput(context, node, kConvBiasTensor);

  return ConvEvalHifiInt16(context, node, params, op_data, input, filter, bias,
                           output);
#else
  return ConvReferenceEvalInt16(context, node);
#endif
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT8() {
  return anet_runtime::micro::RegisterOp(ConvInitXtensa, ConvPrepareXtensa, EvalInt8);
}

ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT16() {
  return anet_runtime::micro::RegisterOp(ConvInitXtensa, ConvPrepareXtensa,
                                   EvalInt16);
}

}  // namespace micro
}  // namespace anet_runtime
