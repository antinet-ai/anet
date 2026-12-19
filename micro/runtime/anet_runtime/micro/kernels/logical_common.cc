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

AnetRuntimeStatus LogicalPrepare(AnetRuntimeContext* context,
                                 AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kLogicalInputTensor1);
  ANET_RUNTIME_ENSURE(context, input1 != nullptr);
  AnetRuntimeTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kLogicalInputTensor2);
  ANET_RUNTIME_ENSURE(context, input2 != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kLogicalOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input1->type, kAnetRuntimeBool);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input2->type, kAnetRuntimeBool);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeBool);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckBroadcastOutputShape(context, input1, input2, output));
  micro_context->DeallocateTempAnetRuntimeTensor(input1);
  micro_context->DeallocateTempAnetRuntimeTensor(input2);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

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
