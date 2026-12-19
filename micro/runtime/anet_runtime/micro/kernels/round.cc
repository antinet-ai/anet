#include "anet_runtime/micro/kernels/internal/reference/round.h"

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus RoundPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeFloat32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, input->type);
  ANET_RUNTIME_ENSURE_EQ(context, output->bytes, input->bytes);
  ANET_RUNTIME_ENSURE_EQ(context, output->dims->size, input->dims->size);
  for (int i = 0; i < output->dims->size; ++i) {
    ANET_RUNTIME_ENSURE_EQ(context, output->dims->data[i], input->dims->data[i]);
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus RoundEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  reference_ops::Round(anet_runtime::micro::GetTensorShape(input),
                       anet_runtime::micro::GetTensorData<float>(input),
                       anet_runtime::micro::GetTensorShape(output),
                       anet_runtime::micro::GetTensorData<float>(output));

  return kAnetRuntimeOk;
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_ROUND() {
  return anet_runtime::micro::RegisterOp(nullptr, RoundPrepare, RoundEval);
}

}  // namespace micro
}  // namespace anet_runtime
