#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/reference/binary_function.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/logical.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
// Input/output tensor index.
const int kLogicalInputTensor1 = 0;
const int kLogicalInputTensor2 = 1;
const int kLogicalOutputTensor = 0;

AnetRuntimeStatus LogicalImpl(AnetRuntimeContext* context, AnetRuntimeNode* node,
                         bool (*func)(bool, bool)) {
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kLogicalInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kLogicalInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kLogicalOutputTensor);

  if (anet_runtime::micro::HaveSameShapes(input1, input2)) {
    reference_ops::BinaryFunction<bool, bool, bool>(
        anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorData<bool>(input1),
        anet_runtime::micro::GetTensorShape(input2),
        anet_runtime::micro::GetTensorData<bool>(input2),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<bool>(output), func);
  } else {
    reference_ops::BroadcastBinaryFunction4DSlow<bool, bool, bool>(
        anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorData<bool>(input1),
        anet_runtime::micro::GetTensorShape(input2),
        anet_runtime::micro::GetTensorData<bool>(input2),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<bool>(output), func);
  }

  return kAnetRuntimeOk;
}

bool LogicalOr(bool x, bool y) { return x || y; }

bool LogicalAnd(bool x, bool y) { return x && y; }

}  // namespace micro
}  // namespace anet_runtime
