#include "anet_runtime/micro/kernels/internal/reference/mul.h"

#include "arm_nnfunctions.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/mul.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/mul.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

void EvalQuantized(AnetRuntimeContext* context, AnetRuntimeNode* node,
                   const OpDataMul* data, const AnetRuntimeEvalTensor* input1,
                   const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output) {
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

  if (need_broadcast) {
    if (input1->type == kAnetRuntimeInt8) {
      reference_integer_ops::BroadcastMul4DSlow(
          op_params, anet_runtime::micro::GetTensorShape(input1),
          anet_runtime::micro::GetTensorData<int8_t>(input1),
          anet_runtime::micro::GetTensorShape(input2),
          anet_runtime::micro::GetTensorData<int8_t>(input2),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int8_t>(output));
    } else if (input1->type == kAnetRuntimeInt16) {
      reference_integer_ops::BroadcastMul4DSlow(
          op_params, anet_runtime::micro::GetTensorShape(input1),
          anet_runtime::micro::GetTensorData<int16_t>(input1),
          anet_runtime::micro::GetTensorShape(input2),
          anet_runtime::micro::GetTensorData<int16_t>(input2),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int16_t>(output));
    }

  } else {
    if (input1->type == kAnetRuntimeInt8) {
      arm_elementwise_mul_s8(
          anet_runtime::micro::GetTensorData<int8_t>(input1),
          anet_runtime::micro::GetTensorData<int8_t>(input2), op_params.input1_offset,
          op_params.input2_offset, anet_runtime::micro::GetTensorData<int8_t>(output),
          op_params.output_offset, op_params.output_multiplier,
          op_params.output_shift, op_params.quantized_activation_min,
          op_params.quantized_activation_max,
          MatchingElementsSize(anet_runtime::micro::GetTensorShape(input1),
                               anet_runtime::micro::GetTensorShape(input2),
                               anet_runtime::micro::GetTensorShape(output)));
    } else if (input1->type == kAnetRuntimeInt16) {
      arm_elementwise_mul_s16(
          anet_runtime::micro::GetTensorData<int16_t>(input1),
          anet_runtime::micro::GetTensorData<int16_t>(input2),
          op_params.input1_offset, op_params.input2_offset,
          anet_runtime::micro::GetTensorData<int16_t>(output),
          op_params.output_offset, op_params.output_multiplier,
          op_params.output_shift, op_params.quantized_activation_min,
          op_params.quantized_activation_max,
          MatchingElementsSize(anet_runtime::micro::GetTensorShape(input1),
                               anet_runtime::micro::GetTensorShape(input2),
                               anet_runtime::micro::GetTensorShape(output)));
    }
  }
}

}  // namespace

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimeMulParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataMul* data = static_cast<const OpDataMul*>(node->user_data);

  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kMulInput2Tensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kMulOutputTensor);

  switch (input1->type) {
    case kAnetRuntimeInt8:
      EvalQuantized(context, node, data, input1, input2, output);
      break;
    case kAnetRuntimeInt16:
      EvalQuantized(context, node, data, input1, input2, output);
      break;
    case kAnetRuntimeInt32:
      EvalMulQuantizedReference(context, node, data, input1, input2, output);
      break;
    case kAnetRuntimeFloat32:
      EvalMulFloatReference(context, node, params, data, input1, input2,
                            output);
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(input1->type), input1->type);
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);

  const OpDataMul* data = static_cast<const OpDataMul*>(node->user_data);
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kMulInput2Tensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kMulOutputTensor);
  ANET_RUNTIME_DCHECK(input1->type == kAnetRuntimeInt8);

  EvalQuantized(context, node, data, input1, input2, output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalInt16(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);

  const OpDataMul* data = static_cast<const OpDataMul*>(node->user_data);
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kMulInput2Tensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kMulOutputTensor);
  ANET_RUNTIME_DCHECK(input1->type == kAnetRuntimeInt16);

  EvalQuantized(context, node, data, input1, input2, output);

  return kAnetRuntimeOk;
}

ANET_MICRO_RUNTIMERegistration Register_MUL() {
  return anet_runtime::micro::RegisterOp(MulInit, MulPrepare, Eval);
}

ANET_MICRO_RUNTIMERegistration Register_MUL_INT8() {
  return anet_runtime::micro::RegisterOp(MulInit, MulPrepare, EvalInt8);
}

ANET_MICRO_RUNTIMERegistration Register_MUL_INT16() {
  return anet_runtime::micro::RegisterOp(MulInit, MulPrepare, EvalInt16);
}

}  // namespace micro
}  // namespace anet_runtime
