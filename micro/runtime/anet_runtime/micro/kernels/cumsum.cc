#include "anet_runtime/micro/kernels/internal/reference/cumsum.h"

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kAxisTensor = 1;
constexpr int kOutputTensor = 0;

constexpr int kCumSumIntegerShift = 20;

// only used with INT8 tensors
struct OpData {
  int32_t output_activation_min;
  int32_t output_activation_max;
  int32_t input_offset;
  int32_t output_offset;
  int32_t input_multiplier;
  int32_t output_multiplier;
  int input_shift;
  int output_shift;
  int left_shift;
};

AnetRuntimeStatus CalculateOpData(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* axis =
      micro_context->AllocateTempInputTensor(node, kAxisTensor);
  ANET_RUNTIME_ENSURE(context, axis != nullptr);

  ANET_RUNTIME_ENSURE(context,
                 input->type == kAnetRuntimeFloat32 || input->type == kAnetRuntimeInt8);
  ANET_RUNTIME_ENSURE_EQ(context, axis->type, kAnetRuntimeInt32);

  ANET_RUNTIME_ENSURE_EQ(context, NumElements(axis), 1);

  ANET_RUNTIME_ENSURE(context, NumDimensions(input) >= 1);

  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE(context, HaveSameShapes(input, output));

  if (output->type == kAnetRuntimeInt8) {
    node->user_data =
        context->AllocatePersistentBuffer(context, sizeof(OpData));
    ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
    OpData* data = static_cast<OpData*>(node->user_data);

    // 8bit -> 8bit general quantized path, with general rescalings
    data->input_offset = -input->params.zero_point;
    data->output_offset = output->params.zero_point;
    data->left_shift = kCumSumIntegerShift;
    const double twice_max_input_scale =
        2 * static_cast<double>(input->params.scale);
    const double real_input_multiplier =
        static_cast<double>(input->params.scale) / twice_max_input_scale;
    const double real_output_multiplier =
        twice_max_input_scale /
        ((1 << data->left_shift) * static_cast<double>(output->params.scale));

    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierSmallerThanOneExp(
        real_input_multiplier, &data->input_multiplier, &data->input_shift));

    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierSmallerThanOneExp(
        real_output_multiplier, &data->output_multiplier, &data->output_shift));

    ANET_RUNTIME_ENSURE_STATUS(CalculateActivationRangeQuantized(
        context, kAnetRuntimeActNone, output, &data->output_activation_min,
        &data->output_activation_max));
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus CumSumPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return CalculateOpData(context, node);
}

AnetRuntimeStatus CumSumEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* axis_tensor =
      anet_runtime::micro::GetEvalInput(context, node, kAxisTensor);

  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  auto* cs_params = static_cast<AnetRuntimeCumsumParams*>(node->builtin_data);
  auto input_shape = anet_runtime::micro::GetTensorShape(input);

  int32_t axis = *anet_runtime::micro::GetTensorData<int32_t>(axis_tensor);
  if (axis < 0) axis += input_shape.DimensionsCount();

  if (axis < 0 || axis >= input_shape.DimensionsCount()) {
    MicroPrintf("CUMSUM Invalid axis: %d", axis);
    return kAnetRuntimeError;
  }

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      reference_ops::CumSum(anet_runtime::micro::GetTensorData<float>(input),
                            input_shape, axis, cs_params->exclusive,
                            cs_params->reverse,
                            anet_runtime::micro::GetTensorData<float>(output));
      return kAnetRuntimeOk;
    } break;

    case kAnetRuntimeInt8: {
      auto* data = static_cast<OpData*>(node->user_data);
      ArithmeticParams params;
      params.left_shift = data->left_shift;
      params.input1_offset = data->input_offset;
      params.input1_multiplier = data->input_multiplier;
      params.input1_shift = data->input_shift;
      params.output_offset = data->output_offset;
      params.output_multiplier = data->output_multiplier;
      params.output_shift = data->output_shift;
      SetActivationParams(data->output_activation_min,
                          data->output_activation_max, &params);
      reference_ops::CumSum(params, anet_runtime::micro::GetTensorData<int8_t>(input),
                            input_shape, axis, cs_params->exclusive,
                            cs_params->reverse,
                            anet_runtime::micro::GetTensorData<int8_t>(output));
      return kAnetRuntimeOk;
    } break;

    default: {
      MicroPrintf("CUMSUM only supports FLOAT32 and INT8, got %s.",
                  AnetRuntimeTypeGetName(output->type));
      return kAnetRuntimeError;
    }
  }

  return kAnetRuntimeError;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_CUMSUM() {
  return anet_runtime::micro::RegisterOp(nullptr, CumSumPrepare, CumSumEval);
}

}  // namespace micro
}  // namespace anet_runtime
