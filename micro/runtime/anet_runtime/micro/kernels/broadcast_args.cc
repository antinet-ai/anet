#include "anet_runtime/micro/kernels/internal/reference/broadcast_args.h"

#include <stdint.h>

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"

namespace anet_runtime {
namespace micro {
namespace {
constexpr int kShape1Tensor = 0;
constexpr int kShape2Tensor = 1;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus BroadcastArgsPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE(context, NumInputs(node) == 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* shape1 =
      micro_context->AllocateTempInputTensor(node, kShape1Tensor);
  AnetRuntimeTensor* shape2 =
      micro_context->AllocateTempInputTensor(node, kShape2Tensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);

  ANET_RUNTIME_ENSURE(context,
                 shape1->type == kAnetRuntimeInt32 || shape1->type == kAnetRuntimeInt64);
  ANET_RUNTIME_ENSURE_EQ(context, shape1->type, shape2->type);
  ANET_RUNTIME_ENSURE_EQ(context, shape1->type, output->type);

  // Ensures the shapes are 1D tensor.
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(shape1), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(shape2), 1);

  // Ensure the shape of the output tensor is compatible
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 1);

  micro_context->DeallocateTempAnetRuntimeTensor(shape1);
  micro_context->DeallocateTempAnetRuntimeTensor(shape2);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus BroadcastArgsEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* shape1 =
      micro::GetEvalInput(context, node, kShape1Tensor);
  const AnetRuntimeEvalTensor* shape2 =
      micro::GetEvalInput(context, node, kShape2Tensor);
  AnetRuntimeEvalTensor* output = micro::GetEvalOutput(context, node, kOutputTensor);

  if (output->type == kAnetRuntimeInt32) {
    reference_ops::BroadcastArgs(
        micro::GetTensorShape(shape1), micro::GetTensorData<int32_t>(shape1),
        micro::GetTensorShape(shape2), micro::GetTensorData<int32_t>(shape2),
        micro::GetTensorShape(output), micro::GetTensorData<int32_t>(output));
  } else {
    reference_ops::BroadcastArgs(
        micro::GetTensorShape(shape1), micro::GetTensorData<int64_t>(shape1),
        micro::GetTensorShape(shape2), micro::GetTensorData<int64_t>(shape2),
        micro::GetTensorShape(output), micro::GetTensorData<int64_t>(output));
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_BROADCAST_ARGS() {
  return anet_runtime::micro::RegisterOp(nullptr, BroadcastArgsPrepare,
                                   BroadcastArgsEval);
}

}  // namespace micro
}  // namespace anet_runtime
