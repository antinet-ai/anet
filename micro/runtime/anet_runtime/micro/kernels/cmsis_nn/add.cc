#include "anet_runtime/micro/kernels/internal/reference/add.h"

#include "arm_nnfunctions.h"
#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/add.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {
constexpr int kInputTensor1 = 0;
constexpr int kInputTensor2 = 1;
constexpr int kOutputTensor = 0;

struct OpData {
  bool requires_broadcast;

  // These fields are used in both the general 8-bit -> 8bit quantized path,
  // and the special 16-bit -> 16bit quantized path
  int input1_shift;
  int input2_shift;
  int32_t output_activation_min;
  int32_t output_activation_max;

  // These fields are used only in the general 8-bit -> 8bit quantized path
  int32_t input1_multiplier;
  int32_t input2_multiplier;
  int32_t output_multiplier;

  int output_shift;
  int left_shift;

  int32_t input1_offset;
  int32_t input2_offset;
  int32_t output_offset;

  // Used only for float evals:
  float output_activation_min_f32;
  float output_activation_max_f32;
};

AnetRuntimeStatus CalculateOpData(AnetRuntimeContext* context, AnetRuntimeAddParams* params,
                             const AnetRuntimeTensor* input1,
                             const AnetRuntimeTensor* input2, AnetRuntimeTensor* output,
                             OpData* data) {
  data->requires_broadcast = !HaveSameShapes(input1, input2);

  if (output->type == kAnetRuntimeInt8 || output->type == kAnetRuntimeInt16) {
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

void UpdateOpParams(anet_runtime::micro::ArithmeticParams* const op_params,
                    const OpData* data) {
  op_params->left_shift = data->left_shift;
  op_params->input1_offset = data->input1_offset;
  op_params->input1_multiplier = data->input1_multiplier;
  op_params->input1_shift = data->input1_shift;
  op_params->input2_offset = data->input2_offset;
  op_params->input2_multiplier = data->input2_multiplier;
  op_params->input2_shift = data->input2_shift;
  op_params->output_offset = data->output_offset;
  op_params->output_multiplier = data->output_multiplier;
  op_params->output_shift = data->output_shift;
  SetActivationParams(data->output_activation_min, data->output_activation_max,
                      op_params);
}

AnetRuntimeStatus EvalAddQuantizedInt8(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                  AnetRuntimeAddParams* params, const OpData* data,
                                  const AnetRuntimeEvalTensor* input1,
                                  const AnetRuntimeEvalTensor* input2,
                                  AnetRuntimeEvalTensor* output) {
  anet_runtime::micro::ArithmeticParams op_params;
  UpdateOpParams(&op_params, data);

  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      anet_runtime::micro::GetTensorShape(input1),
      anet_runtime::micro::GetTensorShape(input2), &op_params);

  if (need_broadcast) {
    reference_integer_ops::BroadcastAdd4DSlow(
        op_params, anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorData<int8_t>(input1),
        anet_runtime::micro::GetTensorShape(input2),
        anet_runtime::micro::GetTensorData<int8_t>(input2),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int8_t>(output));
  } else {
    arm_elementwise_add_s8(
        anet_runtime::micro::GetTensorData<int8_t>(input1),

        anet_runtime::micro::GetTensorData<int8_t>(input2), op_params.input1_offset,
        op_params.input1_multiplier, op_params.input1_shift,
        op_params.input2_offset, op_params.input2_multiplier,
        op_params.input2_shift, op_params.left_shift,
        anet_runtime::micro::GetTensorData<int8_t>(output), op_params.output_offset,
        op_params.output_multiplier, op_params.output_shift,
        op_params.quantized_activation_min, op_params.quantized_activation_max,
        MatchingElementsSize(anet_runtime::micro::GetTensorShape(input1),
                             anet_runtime::micro::GetTensorShape(input2),
                             anet_runtime::micro::GetTensorShape(output)));
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalAddQuantizedInt16(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                   AnetRuntimeAddParams* params, const OpData* data,
                                   const AnetRuntimeEvalTensor* input1,
                                   const AnetRuntimeEvalTensor* input2,
                                   AnetRuntimeEvalTensor* output) {
  anet_runtime::micro::ArithmeticParams op_params;
  UpdateOpParams(&op_params, data);

  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      anet_runtime::micro::GetTensorShape(input1),
      anet_runtime::micro::GetTensorShape(input2), &op_params);

  if (need_broadcast) {
    reference_ops::BroadcastAdd4DSlow(
        op_params, anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorData<int16_t>(input1),
        anet_runtime::micro::GetTensorShape(input2),
        anet_runtime::micro::GetTensorData<int16_t>(input2),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int16_t>(output));
  } else {
    arm_elementwise_add_s16(
        anet_runtime::micro::GetTensorData<int16_t>(input1),
        anet_runtime::micro::GetTensorData<int16_t>(input2), op_params.input1_offset,
        op_params.input1_multiplier, op_params.input1_shift,
        op_params.input2_offset, op_params.input2_multiplier,
        op_params.input2_shift, op_params.left_shift,
        anet_runtime::micro::GetTensorData<int16_t>(output), op_params.output_offset,
        op_params.output_multiplier, op_params.output_shift,
        op_params.quantized_activation_min, op_params.quantized_activation_max,
        MatchingElementsSize(anet_runtime::micro::GetTensorShape(input1),
                             anet_runtime::micro::GetTensorShape(input2),
                             anet_runtime::micro::GetTensorShape(output)));
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalAdd(AnetRuntimeContext* context, AnetRuntimeNode* node,
                     AnetRuntimeAddParams* params, const OpData* data,
                     const AnetRuntimeEvalTensor* input1,
                     const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output) {
  switch (output->type) {
    case kAnetRuntimeFloat32: {
      anet_runtime::micro::ArithmeticParams op_params;
      SetActivationParams(data->output_activation_min_f32,
                          data->output_activation_max_f32, &op_params);
      if (data->requires_broadcast) {
        reference_ops::BroadcastAdd4DSlow(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<float>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<float>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<float>(output));
      } else {
        reference_ops::Add(op_params, anet_runtime::micro::GetTensorShape(input1),
                           anet_runtime::micro::GetTensorData<float>(input1),
                           anet_runtime::micro::GetTensorShape(input2),
                           anet_runtime::micro::GetTensorData<float>(input2),
                           anet_runtime::micro::GetTensorShape(output),
                           anet_runtime::micro::GetTensorData<float>(output));
      }
    } break;
    case kAnetRuntimeInt32: {
      anet_runtime::micro::ArithmeticParams op_params;
      SetActivationParams(std::numeric_limits<int32_t>::lowest(),
                          std::numeric_limits<int32_t>::max(), &op_params);
      if (data->requires_broadcast) {
        reference_ops::BroadcastAdd4DSlow(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int32_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int32_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int32_t>(output));
      } else {
        reference_ops::Add(op_params, anet_runtime::micro::GetTensorShape(input1),
                           anet_runtime::micro::GetTensorData<int32_t>(input1),
                           anet_runtime::micro::GetTensorShape(input2),
                           anet_runtime::micro::GetTensorData<int32_t>(input2),
                           anet_runtime::micro::GetTensorShape(output),
                           anet_runtime::micro::GetTensorData<int32_t>(output));
      }
    } break;
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(output->type), output->type);
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalAddQuantized(AnetRuntimeContext* context, AnetRuntimeNode* node,
                              AnetRuntimeAddParams* params, const OpData* data,
                              const AnetRuntimeEvalTensor* input1,
                              const AnetRuntimeEvalTensor* input2,
                              AnetRuntimeEvalTensor* output) {
  switch (output->type) {
    case kAnetRuntimeInt8: {
      EvalAddQuantizedInt8(context, node, params, data, input1, input2, output);
      break;
    }
    case kAnetRuntimeInt16: {
      EvalAddQuantizedInt16(context, node, params, data, input1, input2,
                            output);
      break;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(output->type), output->type);
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

void* InitAdd(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus PrepareAdd(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kInputTensor1);
  ANET_RUNTIME_ENSURE(context, input1 != nullptr);
  AnetRuntimeTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kInputTensor2);
  ANET_RUNTIME_ENSURE(context, input2 != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, input1->type, output->type);
  ANET_RUNTIME_ENSURE_MSG(
      context,
      input1->type == kAnetRuntimeFloat32 || input1->type == kAnetRuntimeInt32 ||
          input1->type == kAnetRuntimeInt16 || input1->type == kAnetRuntimeInt8,
      "Input data type not supported");
  ANET_RUNTIME_ENSURE_MSG(context, input1->type == input2->type,
                     "Hybrid models are not supported on Antinet micro runtime.");
  ANET_RUNTIME_ENSURE_STATUS(
      CheckBroadcastOutputShape(context, input1, input2, output));

  if (input1->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_EQ(context, input1->params.zero_point, 0);
    ANET_RUNTIME_ENSURE_EQ(context, input2->params.zero_point, 0);
    ANET_RUNTIME_ENSURE_EQ(context, output->params.zero_point, 0);
  }

  OpData* data = static_cast<OpData*>(node->user_data);
  auto* params = reinterpret_cast<AnetRuntimeAddParams*>(node->builtin_data);

  ANET_RUNTIME_ENSURE_STATUS(
      CalculateOpData(context, params, input1, input2, output, data));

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

AnetRuntimeStatus EvalAdd(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<AnetRuntimeAddParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData* data = static_cast<const OpData*>(node->user_data);

  if (output->type == kAnetRuntimeFloat32 || output->type == kAnetRuntimeInt32) {
    ANET_RUNTIME_ENSURE_OK(
        context, EvalAdd(context, node, params, data, input1, input2, output));
  } else if (output->type == kAnetRuntimeInt8 || output->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_OK(context, EvalAddQuantized(context, node, params, data,
                                                input1, input2, output));
  } else {
    MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(output->type),
                output->type);
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalAddInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<AnetRuntimeAddParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(output->type == kAnetRuntimeInt8);
  const OpData* data = static_cast<const OpData*>(node->user_data);

  ANET_RUNTIME_ENSURE_OK(context, EvalAddQuantizedInt8(context, node, params, data,
                                                  input1, input2, output));

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalAddInt16(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<AnetRuntimeAddParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(output->type == kAnetRuntimeInt16);
  const OpData* data = static_cast<const OpData*>(node->user_data);

  ANET_RUNTIME_ENSURE_OK(context, EvalAddQuantizedInt16(context, node, params, data,
                                                   input1, input2, output));

  return kAnetRuntimeOk;
}

ANET_MICRO_RUNTIMERegistration Register_ADD() {
  return anet_runtime::micro::RegisterOp(InitAdd, PrepareAdd, EvalAdd);
}

ANET_MICRO_RUNTIMERegistration Register_ADD_INT8() {
  return anet_runtime::micro::RegisterOp(InitAdd, PrepareAdd, EvalAddInt8);
}

ANET_MICRO_RUNTIMERegistration Register_ADD_INT16() {
  return anet_runtime::micro::RegisterOp(InitAdd, PrepareAdd, EvalAddInt16);
}

}  // namespace micro
}  // namespace anet_runtime
