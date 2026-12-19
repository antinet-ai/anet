#include "signal/micro/kernels/fft_auto_scale_kernel.h"
#include "anet_runtime/micro/kernels/kernel_util.h"

namespace anet_runtime {
namespace micro {
constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;
constexpr int kScaleBitTensor = 1;

AnetRuntimeStatus FftAutoScalePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 2);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* scale_bit =
      micro_context->AllocateTempOutputTensor(node, kScaleBitTensor);
  ANET_RUNTIME_ENSURE(context, scale_bit != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(scale_bit), 0);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, scale_bit->type, kAnetRuntimeInt32);
  ANET_RUNTIME_ENSURE(context, NumElements(input) == NumElements(output));

  micro_context->DeallocateTempAnetRuntimeTensor(scale_bit);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
