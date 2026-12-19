#include <cstdint>

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/prelu.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/prelu.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus CalculatePreluParams(const AnetRuntimeTensor* input,
                                  const AnetRuntimeTensor* alpha,
                                  AnetRuntimeTensor* output, PreluParams* params) {
  if (output->type == kAnetRuntimeInt8 || output->type == kAnetRuntimeInt16) {
    double real_multiplier_1 = static_cast<double>(input->params.scale) /
                               static_cast<double>(output->params.scale);
    double real_multiplier_2 = static_cast<double>(input->params.scale) *
                               static_cast<double>(alpha->params.scale) /
                               static_cast<double>(output->params.scale);
    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(real_multiplier_1,
                                                  &params->output_multiplier_1,
                                                  &params->output_shift_1));
    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(real_multiplier_2,
                                                  &params->output_multiplier_2,
                                                  &params->output_shift_2));

    params->input_offset = -input->params.zero_point;
    params->alpha_offset = -alpha->params.zero_point;
    params->output_offset = output->params.zero_point;
  }

  return kAnetRuntimeOk;
}

void BroadcastPrelu4DSlowFloat(const RuntimeShape& unextended_input1_shape,
                               const float* input1_data,
                               const RuntimeShape& unextended_input2_shape,
                               const float* input2_data,
                               const RuntimeShape& unextended_output_shape,
                               float* output_data) {
  ANET_RUNTIME_DCHECK_LE(unextended_input1_shape.DimensionsCount(), 4);
  ANET_RUNTIME_DCHECK_LE(unextended_input2_shape.DimensionsCount(), 4);
  ANET_RUNTIME_DCHECK_LE(unextended_output_shape.DimensionsCount(), 4);
  const RuntimeShape output_shape =
      RuntimeShape::ExtendedShape(4, unextended_output_shape);

  NdArrayDesc<4> desc1;
  NdArrayDesc<4> desc2;
  NdArrayDescsForElementwiseBroadcast(unextended_input1_shape,
                                      unextended_input2_shape, &desc1, &desc2);

  for (int b = 0; b < output_shape.Dims(0); ++b) {
    for (int y = 0; y < output_shape.Dims(1); ++y) {
      for (int x = 0; x < output_shape.Dims(2); ++x) {
        for (int c = 0; c < output_shape.Dims(3); ++c) {
          auto out_idx = Offset(output_shape, b, y, x, c);
          auto in1_idx = SubscriptToIndex(desc1, b, y, x, c);
          auto in2_idx = SubscriptToIndex(desc2, b, y, x, c);
          auto in1_val = input1_data[in1_idx];
          auto in2_val = input2_data[in2_idx];
          output_data[out_idx] = in1_val >= 0.0f ? in1_val : in1_val * in2_val;
        }
      }
    }
  }
}

AnetRuntimeStatus PreluPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  PreluParams* params = static_cast<PreluParams*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* alpha = micro_context->AllocateTempInputTensor(node, 1);
  ANET_RUNTIME_ENSURE(context, alpha != nullptr);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  // The broadcast evaluation extends every shape to four dimensions.
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) <= 4 &&
                                   NumDimensions(alpha) <= 4 &&
                                   NumDimensions(output) <= 4);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckBroadcastOutputShape(context, input, alpha, output));

  ANET_RUNTIME_ENSURE_OK(context,
                    CalculatePreluParams(input, alpha, output, params));

  if (output->type == kAnetRuntimeInt16) {
    // Make sure alpha type is Int8 when Output is Int16
    ANET_RUNTIME_ENSURE(context, alpha->type == kAnetRuntimeInt8);
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(alpha);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
