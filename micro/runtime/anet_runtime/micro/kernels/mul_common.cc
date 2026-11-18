#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/mul.h"
#include "anet_runtime/micro/kernels/internal/reference/mul.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/mul.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
const int kMulInput1Tensor = 0;
const int kMulInput2Tensor = 1;
const int kMulOutputTensor = 0;

void* MulInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataMul));
}

AnetRuntimeStatus CalculateOpDataMul(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                AnetRuntimeMulParams* params, OpDataMul* data) {
  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kMulInput1Tensor);
  ANET_RUNTIME_ENSURE(context, input1 != nullptr);
  AnetRuntimeTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kMulInput2Tensor);
  ANET_RUNTIME_ENSURE(context, input2 != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kMulOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input1->type, input2->type);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input1->type, output->type);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckBroadcastOutputShape(context, input1, input2, output));

  if (output->type == kAnetRuntimeInt8 || output->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_STATUS(CalculateActivationRangeQuantized(
        context, params->activation, output, &data->output_activation_min,
        &data->output_activation_max));

    double real_multiplier = static_cast<double>(input1->params.scale) *
                             static_cast<double>(input2->params.scale) /
                             static_cast<double>(output->params.scale);
    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(
        real_multiplier, &data->output_multiplier, &data->output_shift));

    data->input1_zero_point = input1->params.zero_point;
    data->input2_zero_point = input2->params.zero_point;
    data->output_zero_point = output->params.zero_point;

    if (input1->type == kAnetRuntimeInt16) {
      ANET_RUNTIME_ENSURE_EQ(context, data->input1_zero_point, 0);
      ANET_RUNTIME_ENSURE_EQ(context, data->input2_zero_point, 0);
      ANET_RUNTIME_ENSURE_EQ(context, data->output_zero_point, 0);
    }
  } else if (output->type == kAnetRuntimeInt32) {
    CalculateActivationRange(params->activation, &data->output_activation_min,
                             &data->output_activation_max);
  } else {
    CalculateActivationRange(params->activation,
                             &data->output_activation_min_f32,
                             &data->output_activation_max_f32);
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input1);
  micro_context->DeallocateTempAnetRuntimeTensor(input2);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MulPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimeMulParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  OpDataMul* data = static_cast<OpDataMul*>(node->user_data);

  return CalculateOpDataMul(context, node, params, data);
}

AnetRuntimeStatus EvalMulQuantizedReference(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                       const OpDataMul* data,
                                       const AnetRuntimeEvalTensor* input1,
                                       const AnetRuntimeEvalTensor* input2,
                                       AnetRuntimeEvalTensor* output) {
  anet_runtime::micro::ArithmeticParams op_params = {};
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;
  op_params.float_activation_max = data->output_activation_max_f32;
  op_params.input1_offset = -data->input1_zero_point;
  op_params.input2_offset = -data->input2_zero_point;
  op_params.output_offset = data->output_zero_point;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;

  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      anet_runtime::micro::GetTensorShape(input1),
      anet_runtime::micro::GetTensorShape(input2), &op_params);

  if (input1->type == kAnetRuntimeInt8) {
    if (need_broadcast) {
      reference_integer_ops::BroadcastMul4DSlow(
          op_params, anet_runtime::micro::GetTensorShape(input1),
          anet_runtime::micro::GetTensorData<int8_t>(input1),
          anet_runtime::micro::GetTensorShape(input2),
          anet_runtime::micro::GetTensorData<int8_t>(input2),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int8_t>(output));
    } else {
      reference_integer_ops::Mul(op_params,
                                 anet_runtime::micro::GetTensorShape(input1),
                                 anet_runtime::micro::GetTensorData<int8_t>(input1),
                                 anet_runtime::micro::GetTensorShape(input2),
                                 anet_runtime::micro::GetTensorData<int8_t>(input2),
                                 anet_runtime::micro::GetTensorShape(output),
                                 anet_runtime::micro::GetTensorData<int8_t>(output));
    }
  } else if (input1->type == kAnetRuntimeInt32) {
    if (need_broadcast) {
      reference_ops::BroadcastMul4DSlow(
          op_params, anet_runtime::micro::GetTensorShape(input1),
          anet_runtime::micro::GetTensorData<int32_t>(input1),
          anet_runtime::micro::GetTensorShape(input2),
          anet_runtime::micro::GetTensorData<int32_t>(input2),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int32_t>(output));
    } else {
      reference_ops::Mul(op_params, anet_runtime::micro::GetTensorShape(input1),
                         anet_runtime::micro::GetTensorData<int32_t>(input1),
                         anet_runtime::micro::GetTensorShape(input2),
                         anet_runtime::micro::GetTensorData<int32_t>(input2),
                         anet_runtime::micro::GetTensorShape(output),
                         anet_runtime::micro::GetTensorData<int32_t>(output));
    }
  } else if (input1->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_EQ(context, op_params.input1_offset, 0);
    ANET_RUNTIME_ENSURE_EQ(context, op_params.input2_offset, 0);
    ANET_RUNTIME_ENSURE_EQ(context, op_params.output_offset, 0);

    if (need_broadcast) {
      reference_integer_ops::BroadcastMul4DSlow(
          op_params, anet_runtime::micro::GetTensorShape(input1),
          anet_runtime::micro::GetTensorData<int16_t>(input1),
          anet_runtime::micro::GetTensorShape(input2),
          anet_runtime::micro::GetTensorData<int16_t>(input2),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int16_t>(output));
    } else {
      reference_integer_ops::Mul(op_params,
                                 anet_runtime::micro::GetTensorShape(input1),
                                 anet_runtime::micro::GetTensorData<int16_t>(input1),
                                 anet_runtime::micro::GetTensorShape(input2),
                                 anet_runtime::micro::GetTensorData<int16_t>(input2),
                                 anet_runtime::micro::GetTensorShape(output),
                                 anet_runtime::micro::GetTensorData<int16_t>(output));
    }
  }
  return kAnetRuntimeOk;
}

void EvalMulFloatReference(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           AnetRuntimeMulParams* params, const OpDataMul* data,
                           const AnetRuntimeEvalTensor* input1,
                           const AnetRuntimeEvalTensor* input2,
                           AnetRuntimeEvalTensor* output) {
  anet_runtime::micro::ArithmeticParams op_params = {};
  op_params.float_activation_min = data->output_activation_min_f32;
  op_params.float_activation_max = data->output_activation_max_f32;

  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      anet_runtime::micro::GetTensorShape(input1),
      anet_runtime::micro::GetTensorShape(input2), &op_params);

  if (need_broadcast) {
    reference_ops::BroadcastMul4DSlow(
        op_params, anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorData<float>(input1),
        anet_runtime::micro::GetTensorShape(input2),
        anet_runtime::micro::GetTensorData<float>(input2),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<float>(output));
  } else {
    reference_ops::Mul(op_params, anet_runtime::micro::GetTensorShape(input1),
                       anet_runtime::micro::GetTensorData<float>(input1),
                       anet_runtime::micro::GetTensorShape(input2),
                       anet_runtime::micro::GetTensorData<float>(input2),
                       anet_runtime::micro::GetTensorShape(output),
                       anet_runtime::micro::GetTensorData<float>(output));
  }
}

}  // namespace micro
}  // namespace anet_runtime
