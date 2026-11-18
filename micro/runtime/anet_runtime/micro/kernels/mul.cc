#include "anet_runtime/micro/kernels/mul.h"

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/mul.h"
#include "anet_runtime/micro/kernels/internal/reference/mul.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus MulEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimeMulParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataMul* data = static_cast<const OpDataMul*>(node->user_data);

  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kMulInput2Tensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kMulOutputTensor);

  switch (input1->type) {
    case kAnetRuntimeInt8:
    case kAnetRuntimeInt16:
    case kAnetRuntimeInt32:
      EvalMulQuantizedReference(context, node, data, input1, input2, output);
      break;
    case kAnetRuntimeFloat32:
      EvalMulFloatReference(context, node, params, data, input1, input2,
                            output);
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(input1->type), input1->type);
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

ANET_MICRO_RUNTIMERegistration Register_MUL() {
  return anet_runtime::micro::RegisterOp(MulInit, MulPrepare, MulEval);
}

}  // namespace micro
}  // namespace anet_runtime
