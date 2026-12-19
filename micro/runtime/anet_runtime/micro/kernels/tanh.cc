#include "anet_runtime/micro/kernels/tanh.h"

#include <cstddef>
#include <cstdint>
#include <new>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

void* TanhInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  void* data = context->AllocatePersistentBuffer(context, sizeof(OpDataTanh));
  if (data == nullptr) {
    return nullptr;
  }
  return new (data) OpDataTanh();
}

AnetRuntimeStatus TanhPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
  OpDataTanh* data = static_cast<OpDataTanh*>(node->user_data);

  return CalculateArithmeticOpDataTanh(context, node, data);
}

AnetRuntimeStatus TanhEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kTanhInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kTanhOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataTanh& data = *static_cast<const OpDataTanh*>(node->user_data);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      TanhEvalReference<float>(data, input, output);
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt16: {
      TanhEvalReference<int16_t>(data, input, output);
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt8: {
      TanhEvalReference<int8_t>(data, input, output);
      return kAnetRuntimeOk;
    }
    default: {
      MicroPrintf("Input %s, output %s not supported.",
                  AnetRuntimeTypeGetName(input->type),
                  AnetRuntimeTypeGetName(output->type));
      return kAnetRuntimeError;
    }
  }
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_TANH() {
  return anet_runtime::micro::RegisterOp(TanhInit, TanhPrepare, TanhEval);
}

}  // namespace micro
}  // namespace anet_runtime
