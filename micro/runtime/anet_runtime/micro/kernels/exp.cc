#include "anet_runtime/micro/kernels/internal/reference/exp.h"

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus ExpPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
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

AnetRuntimeStatus ExpEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  int flat_size = MatchingFlatSize(anet_runtime::micro::GetTensorShape(input),
                                   anet_runtime::micro::GetTensorShape(output));

  if (input->type == kAnetRuntimeFloat32) {
    reference_ops::Exp(anet_runtime::micro::GetTensorData<float>(input),
                       static_cast<size_t>(flat_size),
                       anet_runtime::micro::GetTensorData<float>(output));
  } else {
    MicroPrintf("Type %s (%d) currently not supported by Exp.",
                AnetRuntimeTypeGetName(input->type), input->type);
    return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_EXP() {
  return anet_runtime::micro::RegisterOp(nullptr, ExpPrepare, ExpEval);
}

}  // namespace micro
}  // namespace anet_runtime
