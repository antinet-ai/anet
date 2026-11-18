#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/leaky_relu.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/leaky_relu.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
// Input/output tensor index.
const int kInputTensor = 0;
const int kOutputTensor = 0;

AnetRuntimeStatus CalculateOpDataLeakyRelu(AnetRuntimeContext* context,
                                      AnetRuntimeNode* node) {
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
  ANET_RUNTIME_ENSURE(context, NumElements(input) == NumElements(output));

  if (output->type == kAnetRuntimeInt8 || output->type == kAnetRuntimeInt16) {
    LeakyReluOpData* data = static_cast<LeakyReluOpData*>(node->user_data);
    const auto* params =
        static_cast<AnetRuntimeLeakyReluParams*>(node->builtin_data);

    data->input_zero_point = input->params.zero_point;
    data->output_zero_point = output->params.zero_point;

    int output_shift_alpha;
    double alpha_multiplier = static_cast<double>(input->params.scale) *
                              static_cast<double>(params->alpha) /
                              static_cast<double>(output->params.scale);
    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(
        alpha_multiplier, &data->output_multiplier_alpha, &output_shift_alpha));
    data->output_shift_alpha = static_cast<int32_t>(output_shift_alpha);

    int output_shift_identity;
    double identity_multiplier = static_cast<double>(input->params.scale) /
                                 static_cast<double>(output->params.scale);
    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(
        identity_multiplier, &data->output_multiplier_identity,
        &output_shift_identity));
    data->output_shift_identity = static_cast<int32_t>(output_shift_identity);
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus LeakyReluPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return CalculateOpDataLeakyRelu(context, node);
}

}  // namespace micro
}  // namespace anet_runtime
