#include "anet_runtime/micro/kernels/logistic.h"

#include <cstdint>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus LogisticEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kLogisticInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kLogisticOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataLogistic& data =
      *static_cast<const OpDataLogistic*>(node->user_data);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      LogisticEvalReference<float>(data, input, output);
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt16: {
      LogisticEvalReference<int16_t>(data, input, output);
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt8: {
      LogisticEvalReference<int8_t>(data, input, output);
      return kAnetRuntimeOk;
    }
    default: {
      // TODO(b/141211002): Also support other data types once we have supported
      // temporary tensors in ANET_MICRO_RUNTIME.
      MicroPrintf("Input %s, output %s not supported.",
                  AnetRuntimeTypeGetName(input->type),
                  AnetRuntimeTypeGetName(output->type));
      return kAnetRuntimeError;
    }
  }
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_LOGISTIC() {
  return anet_runtime::micro::RegisterOp(LogisticInitReference,
                                   LogisticPrepareReference, LogisticEval);
}
}  // namespace micro
}  // namespace anet_runtime
