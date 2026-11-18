#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus ZerosLikePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckElementwiseOutputShape(context, input, output));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

template <typename T>
void resetZeros(T* out, const int num_elements) {
  for (int i = 0; i < num_elements; ++i) {
    out[i] = static_cast<T>(0);
  }
}

AnetRuntimeStatus ZerosLikeEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  int flat_size = MatchingFlatSize(anet_runtime::micro::GetTensorShape(input),
                                   anet_runtime::micro::GetTensorShape(output));
  switch (input->type) {
    case kAnetRuntimeInt64:
      resetZeros(anet_runtime::micro::GetTensorData<int64_t>(output), flat_size);
      break;
    case kAnetRuntimeInt32:
      resetZeros(anet_runtime::micro::GetTensorData<int32_t>(output), flat_size);
      break;
    case kAnetRuntimeInt8:
      resetZeros(anet_runtime::micro::GetTensorData<int8_t>(output), flat_size);
      break;
    case kAnetRuntimeFloat32:
      resetZeros(anet_runtime::micro::GetTensorData<float>(output), flat_size);
      break;
    default:
      MicroPrintf(
          "ZerosLike only currently supports int64, int32, "
          "and float32, got %d.",
          input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_ZEROS_LIKE() {
  return anet_runtime::micro::RegisterOp(nullptr, ZerosLikePrepare, ZerosLikeEval);
}

}  // namespace micro
}  // namespace anet_runtime
