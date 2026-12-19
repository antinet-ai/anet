#include "anet_runtime/micro/kernels/internal/reference/prelu.h"

#include <cstdint>

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/prelu.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
void* PreluInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(PreluParams));
}

AnetRuntimeStatus PreluEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const PreluParams& params =
      *(static_cast<const PreluParams*>(node->user_data));

  const AnetRuntimeEvalTensor* input = anet_runtime::micro::GetEvalInput(context, node, 0);
  const AnetRuntimeEvalTensor* alpha = anet_runtime::micro::GetEvalInput(context, node, 1);
  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, 0);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      BroadcastPrelu4DSlowFloat(anet_runtime::micro::GetTensorShape(input),
                                anet_runtime::micro::GetTensorData<float>(input),
                                anet_runtime::micro::GetTensorShape(alpha),
                                anet_runtime::micro::GetTensorData<float>(alpha),
                                anet_runtime::micro::GetTensorShape(output),
                                anet_runtime::micro::GetTensorData<float>(output));
      return kAnetRuntimeOk;
    } break;
    case kAnetRuntimeInt8: {
      reference_ops::BroadcastPrelu4DSlow(
          params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int8_t>(input),
          anet_runtime::micro::GetTensorShape(alpha),
          anet_runtime::micro::GetTensorData<int8_t>(alpha),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int8_t>(output));
      return kAnetRuntimeOk;
    } break;
    case kAnetRuntimeInt16: {
      reference_ops::BroadcastPrelu4DSlow(
          params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int16_t>(input),
          anet_runtime::micro::GetTensorShape(alpha),
          anet_runtime::micro::GetTensorData<int8_t>(alpha),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int16_t>(output));
      return kAnetRuntimeOk;
    } break;
    default:
      MicroPrintf("Input type '%s' is not supported.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
  }
}

ANET_MICRO_RUNTIMERegistration Register_PRELU() {
  return anet_runtime::micro::RegisterOp(PreluInit, PreluPrepare, PreluEval);
}

}  // namespace micro
}  // namespace anet_runtime
