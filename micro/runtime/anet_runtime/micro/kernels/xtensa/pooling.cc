#include "anet_runtime/micro/kernels/pooling.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_pooling.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus AverageEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
#if defined(HIFI5)
  auto* op_data = static_cast<const XtensaOpDataPooling*>(node->user_data);
  const OpDataPooling* reference_op_data = &(op_data->reference_op_data);
#else
  const OpDataPooling* reference_op_data =
      static_cast<const OpDataPooling*>(node->user_data);
#endif

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  // Inputs and outputs share the same type, guaranteed by the converter.
  switch (input->type) {
    case kAnetRuntimeFloat32: {
      AveragePoolingEvalFloat(context, node, params, reference_op_data, input,
                              output);
      break;
    }
    case kAnetRuntimeInt8: {
#if defined(HIFI5)
      AverageEvalQuantizedHifi(context, node, params, op_data, input, output);
#elif defined(VISION_P6)
      const auto& op_data =
          *(reinterpret_cast<XtensaOpDataPooling*>(node->user_data));
      PoolEvalVision(context, node, *params, op_data, input, output);
#else
      AveragePoolingEvalQuantized<int8_t>(context, node, params,
                                          reference_op_data, input, output);
#endif
      break;
    }
    case kAnetRuntimeInt16: {
      AveragePoolingEvalQuantized<int16_t>(context, node, params,
                                           reference_op_data, input, output);
      break;
    }
    default: {
      MicroPrintf("Input type %s is not currently supported",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MaxEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
#if defined(HIFI5)
  auto* op_data = static_cast<const XtensaOpDataPooling*>(node->user_data);
  const OpDataPooling* reference_op_data = &(op_data->reference_op_data);
#else
  const OpDataPooling* reference_op_data =
      static_cast<const OpDataPooling*>(node->user_data);
#endif

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      MaxPoolingEvalFloat(context, node, params, reference_op_data, input,
                          output);
      break;
    }
    case kAnetRuntimeInt8: {
#if defined(HIFI5)
      MaxEvalQuantizedHifi(context, node, params, op_data, input, output);
#elif defined(VISION_P6)
      const auto& op_data =
          *(reinterpret_cast<XtensaOpDataPooling*>(node->user_data));
      PoolEvalVision(context, node, *params, op_data, input, output);
#else
      MaxPoolingEvalQuantized<int8_t>(context, node, params, reference_op_data,
                                      input, output);
#endif
      break;
    }
    case kAnetRuntimeInt16: {
      MaxPoolingEvalQuantized<int16_t>(context, node, params, reference_op_data,
                                       input, output);
      break;
    }
    default: {
      MicroPrintf("Type %s not currently supported.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
    }
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_AVERAGE_POOL_2D() {
#if defined(HIFI5)
  return anet_runtime::micro::RegisterOp(XtensaPoolingInit, AveragePrepareHifi,
                                   AverageEval);
#elif defined(VISION_P6)
  return anet_runtime::micro::RegisterOp(XtensaPoolingInit, AvgPoolingPrepareVision,
                                   AverageEval);
#else
  return anet_runtime::micro::RegisterOp(XtensaPoolingInit, PoolingPrepare,
                                   AverageEval);
#endif
}

ANET_MICRO_RUNTIMERegistration Register_MAX_POOL_2D() {
#if defined(HIFI5)
  return anet_runtime::micro::RegisterOp(XtensaPoolingInit, MaxPrepareHifi, MaxEval);
#elif defined(VISION_P6)
  return anet_runtime::micro::RegisterOp(XtensaPoolingInit, MaxPoolingPrepareVision,
                                   MaxEval);
#else
  return anet_runtime::micro::RegisterOp(XtensaPoolingInit, PoolingPrepare, MaxEval);
#endif
}

ANET_MICRO_RUNTIMERegistration Register_AVERAGE_POOL_2D_INT16() {
  return Register_AVERAGE_POOL_2D();
}

ANET_MICRO_RUNTIMERegistration Register_MAX_POOL_2D_INT16() { return Register_MAX_POOL_2D(); }

}  // namespace micro
}  // namespace anet_runtime
