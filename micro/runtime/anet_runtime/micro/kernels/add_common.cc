#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/add.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/add.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/add.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
const int kAddInputTensor1 = 0;
const int kAddInputTensor2 = 1;
const int kAddOutputTensor = 0;

AnetRuntimeStatus CalculateOpDataAdd(AnetRuntimeContext* context, AnetRuntimeAddParams* params,
                                const AnetRuntimeTensor* input1,
                                const AnetRuntimeTensor* input2,
                                AnetRuntimeTensor* output, OpDataAdd* data) {
  data->requires_broadcast = !HaveSameShapes(input1, input2);

  if (output->type == kAnetRuntimeInt8 || output->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE(context, output->quantization.type != kAnetRuntimeNoQuantization);

    // 8bit -> 8bit general quantized path, with general rescalings
    data->input1_offset = -input1->params.zero_point;
    data->input2_offset = -input2->params.zero_point;
    data->output_offset = output->params.zero_point;
    data->left_shift = (output->type == kAnetRuntimeInt16) ? 15 : 20;
    const double twice_max_input_scale =
        2 * static_cast<double>(
                std::max(input1->params.scale, input2->params.scale));
    const double real_input1_multiplier =
        static_cast<double>(input1->params.scale) / twice_max_input_scale;
    const double real_input2_multiplier =
        static_cast<double>(input2->params.scale) / twice_max_input_scale;
    const double real_output_multiplier =
        twice_max_input_scale /
        ((1 << data->left_shift) * static_cast<double>(output->params.scale));

    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierSmallerThanOneExp(
        real_input1_multiplier, &data->input1_multiplier, &data->input1_shift));

    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierSmallerThanOneExp(
        real_input2_multiplier, &data->input2_multiplier, &data->input2_shift));

    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierSmallerThanOneExp(
        real_output_multiplier, &data->output_multiplier, &data->output_shift));

    ANET_RUNTIME_ENSURE_STATUS(CalculateActivationRangeQuantized(
        context, params->activation, output, &data->output_activation_min,
        &data->output_activation_max));
  } else if (output->type == kAnetRuntimeFloat32) {
    CalculateActivationRange(params->activation,
                             &data->output_activation_min_f32,
                             &data->output_activation_max_f32);
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus AddPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kAddInputTensor1);
  ANET_RUNTIME_ENSURE(context, input1 != nullptr);
  AnetRuntimeTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kAddInputTensor2);
  ANET_RUNTIME_ENSURE(context, input2 != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kAddOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input1->type, output->type);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input2->type, output->type);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckBroadcastOutputShape(context, input1, input2, output));

  OpDataAdd* data = static_cast<OpDataAdd*>(node->user_data);
  auto* params = reinterpret_cast<AnetRuntimeAddParams*>(node->builtin_data);

  ANET_RUNTIME_ENSURE_STATUS(
      CalculateOpDataAdd(context, params, input1, input2, output, data));

  if (output->type == kAnetRuntimeInt32) {
    // Only support int32 unquantized add for now.
    ANET_RUNTIME_ENSURE_EQ(context, input1->quantization.type,
                      kAnetRuntimeNoQuantization);
    ANET_RUNTIME_ENSURE_EQ(context, input2->quantization.type,
                      kAnetRuntimeNoQuantization);
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input1);
  micro_context->DeallocateTempAnetRuntimeTensor(input2);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
