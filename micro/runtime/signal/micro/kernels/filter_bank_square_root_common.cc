#include "signal/micro/kernels/filter_bank_square_root.h"
#include "anet_runtime/micro/kernels/kernel_util.h"

namespace anet_runtime {
namespace micro {
constexpr int kInputTensor = 0;
constexpr int kScaleBitsTensor = 1;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus FilterBankSquareRootPrepare(AnetRuntimeContext* context,
                                         AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  AnetRuntimeTensor* scale_bits =
      micro_context->AllocateTempInputTensor(node, kScaleBitsTensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, scale_bits != nullptr);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(scale_bits), 0);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 1);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeUInt64);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, scale_bits->type, kAnetRuntimeInt32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeUInt32);
  ANET_RUNTIME_ENSURE(context, NumElements(input) == NumElements(output));
  ANET_RUNTIME_ENSURE_EQ(context, NumElements(scale_bits), 1);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(scale_bits);
  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
