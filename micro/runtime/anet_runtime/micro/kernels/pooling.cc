#include "anet_runtime/micro/kernels/internal/reference/pooling.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/pooling.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus AverageEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataPooling* data =
      static_cast<const OpDataPooling*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  // Inputs and outputs share the same type, guaranteed by the converter.
  switch (input->type) {
    case kAnetRuntimeFloat32:
      AveragePoolingEvalFloat(context, node, params, data, input, output);
      break;
    case kAnetRuntimeInt8:
      AveragePoolingEvalQuantized<int8_t>(context, node, params, data, input,
                                          output);
      break;
    case kAnetRuntimeInt16:
      AveragePoolingEvalQuantized<int16_t>(context, node, params, data, input,
                                           output);
      break;
    default:
      MicroPrintf("Input type %s is not currently supported",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MaxEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataPooling* data =
      static_cast<const OpDataPooling*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  switch (input->type) {
    case kAnetRuntimeFloat32:
      MaxPoolingEvalFloat(context, node, params, data, input, output);
      break;
    case kAnetRuntimeInt8:
      MaxPoolingEvalQuantized<int8_t>(context, node, params, data, input,
                                      output);
      break;
    case kAnetRuntimeInt16:
      MaxPoolingEvalQuantized<int16_t>(context, node, params, data, input,
                                       output);
      break;
    default:
      MicroPrintf("Type %s not currently supported.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

void* PoolInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataPooling));
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_AVERAGE_POOL_2D() {
  return anet_runtime::micro::RegisterOp(PoolInit, PoolingPrepare, AverageEval);
}

ANET_MICRO_RUNTIMERegistration Register_MAX_POOL_2D() {
  return anet_runtime::micro::RegisterOp(PoolInit, PoolingPrepare, MaxEval);
}

}  // namespace micro
}  // namespace anet_runtime
