#include <cstdint>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/micro_ops.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace {

constexpr int kInputTensor = 0;
constexpr int kTargetIndicesTensor = 1;
constexpr int kThresholdsTensor = 2;
constexpr int kDetectedTensor = 0;
constexpr int kTargetPosteriorsTensor = 1;

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 3);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 2);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* target_indices =
      micro_context->AllocateTempInputTensor(node, kTargetIndicesTensor);
  ANET_RUNTIME_ENSURE(context, target_indices != nullptr);
  AnetRuntimeTensor* thresholds =
      micro_context->AllocateTempInputTensor(node, kThresholdsTensor);
  ANET_RUNTIME_ENSURE(context, thresholds != nullptr);
  AnetRuntimeTensor* detected =
      micro_context->AllocateTempOutputTensor(node, kDetectedTensor);
  ANET_RUNTIME_ENSURE(context, detected != nullptr);
  AnetRuntimeTensor* target_posteriors =
      micro_context->AllocateTempOutputTensor(node, kTargetPosteriorsTensor);
  ANET_RUNTIME_ENSURE(context, target_posteriors != nullptr);

  // Historically Hotword models produce 2D output [1, N].
  ANET_RUNTIME_ENSURE(context,
                 NumDimensions(input) == 1 || NumDimensions(input) == 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(target_indices), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(thresholds), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(detected), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(target_posteriors), 1);

  const int num_targets = target_indices->dims->data[0];
  ANET_RUNTIME_ENSURE_EQ(context, thresholds->dims->data[0], num_targets);
  ANET_RUNTIME_ENSURE_EQ(context, detected->dims->data[0], num_targets);
  ANET_RUNTIME_ENSURE_EQ(context, target_posteriors->dims->data[0], num_targets);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeInt32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, target_indices->type, kAnetRuntimeInt32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, thresholds->type, kAnetRuntimeInt32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, detected->type, kAnetRuntimeBool);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, target_posteriors->type, kAnetRuntimeInt32);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(target_indices);
  micro_context->DeallocateTempAnetRuntimeTensor(thresholds);
  micro_context->DeallocateTempAnetRuntimeTensor(detected);
  micro_context->DeallocateTempAnetRuntimeTensor(target_posteriors);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  ANET_RUNTIME_DCHECK(input != nullptr);
  const AnetRuntimeEvalTensor* target_indices =
      anet_runtime::micro::GetEvalInput(context, node, kTargetIndicesTensor);
  ANET_RUNTIME_DCHECK(target_indices != nullptr);
  const AnetRuntimeEvalTensor* thresholds =
      anet_runtime::micro::GetEvalInput(context, node, kThresholdsTensor);
  ANET_RUNTIME_DCHECK(thresholds != nullptr);
  AnetRuntimeEvalTensor* detected =
      anet_runtime::micro::GetEvalOutput(context, node, kDetectedTensor);
  ANET_RUNTIME_DCHECK(detected != nullptr);
  AnetRuntimeEvalTensor* target_posteriors =
      anet_runtime::micro::GetEvalOutput(context, node, kTargetPosteriorsTensor);
  ANET_RUNTIME_DCHECK(target_posteriors != nullptr);

  const int32_t* input_data = anet_runtime::micro::GetTensorData<int32_t>(input);
  const int32_t* target_indices_data =
      anet_runtime::micro::GetTensorData<int32_t>(target_indices);
  const int32_t* thresholds_data =
      anet_runtime::micro::GetTensorData<int32_t>(thresholds);
  bool* detected_data = anet_runtime::micro::GetTensorData<bool>(detected);
  int32_t* target_posteriors_data =
      anet_runtime::micro::GetTensorData<int32_t>(target_posteriors);

  const int32_t input_size = ElementCount(*input->dims);
  const int num_targets = detected->dims->data[0];
  for (int i = 0; i < num_targets; ++i) {
    const int32_t target_idx = target_indices_data[i];
    if (target_idx < 0 || target_idx >= input_size) {
      return kAnetRuntimeError;
    }
    detected_data[i] = input_data[target_idx] >= thresholds_data[i];
    target_posteriors_data[i] = input_data[target_idx];
  }
  return kAnetRuntimeOk;
}

}  // namespace

namespace micro {
ANET_MICRO_RUNTIMERegistration Register_BASIC_CLASSIFIER() {
  return anet_runtime::micro::RegisterOp(nullptr, Prepare, Eval);
}
}  // namespace micro

}  // namespace anet_runtime
