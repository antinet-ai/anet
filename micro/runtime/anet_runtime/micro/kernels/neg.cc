#include "anet_runtime/micro/kernels/internal/reference/neg.h"

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus NegEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  switch (input->type) {
    // TODO(wangtz): handle for kAnetRuntimeInt8
    case kAnetRuntimeFloat32:
      reference_ops::Negate(anet_runtime::micro::GetTensorShape(input),
                            anet_runtime::micro::GetTensorData<float>(input),
                            anet_runtime::micro::GetTensorShape(output),
                            anet_runtime::micro::GetTensorData<float>(output));
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_NEG() {
  return anet_runtime::micro::RegisterOp(nullptr, PrepareSameTypeElementwise,
                                         NegEval);
}

}  // namespace micro
}  // namespace anet_runtime
