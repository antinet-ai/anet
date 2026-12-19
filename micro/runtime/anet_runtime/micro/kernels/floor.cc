#include "anet_runtime/micro/kernels/internal/reference/floor.h"

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus FloorEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeFloat32);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  reference_ops::Floor(anet_runtime::micro::GetTensorShape(input),
                       anet_runtime::micro::GetTensorData<float>(input),
                       anet_runtime::micro::GetTensorShape(output),
                       anet_runtime::micro::GetTensorData<float>(output));
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_FLOOR() {
  return anet_runtime::micro::RegisterOp(nullptr, PrepareSameTypeElementwise,
                                         FloorEval);
}

}  // namespace micro
}  // namespace anet_runtime
