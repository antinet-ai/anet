#include "anet_runtime/micro/kernels/mul.h"

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/mul.h"
#include "anet_runtime/micro/kernels/internal/reference/mul.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
AnetRuntimeStatus EvalMulQuantizedHiFi(AnetRuntimeContext* context, AnetRuntimeNode* node,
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

  if (output->type == kAnetRuntimeInt8) {
    int err;
    const RuntimeShape extended_input1_shape =
        RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(input1));
    const RuntimeShape extended_input2_shape =
        RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(input2));
    const RuntimeShape extended_output_shape =
        RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(output));

    err = xa_nn_elm_mul_broadcast_4D_asym8sxasym8s_asym8s(
        anet_runtime::micro::GetTensorData<int8_t>(output),
        extended_output_shape.DimsData(), op_params.output_offset,
        op_params.output_shift, op_params.output_multiplier,
        op_params.quantized_activation_min, op_params.quantized_activation_max,
        anet_runtime::micro::GetTensorData<int8_t>(input1),
        extended_input1_shape.DimsData(), op_params.input1_offset,
        anet_runtime::micro::GetTensorData<int8_t>(input2),
        extended_input2_shape.DimsData(), op_params.input2_offset);

    ANET_RUNTIME_ENSURE(context, err == 0);
  }
  if (output->type == kAnetRuntimeInt16) {
    int err;
    const RuntimeShape extended_input1_shape =
        RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(input1));
    const RuntimeShape extended_input2_shape =
        RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(input2));
    const RuntimeShape extended_output_shape =
        RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(output));

    err = xa_nn_elm_mul_broadcast_4D_sym16sxsym16s_sym16s(
        anet_runtime::micro::GetTensorData<int16_t>(output),
        extended_output_shape.DimsData(), op_params.output_shift,
        op_params.output_multiplier, op_params.quantized_activation_min,
        op_params.quantized_activation_max,
        anet_runtime::micro::GetTensorData<int16_t>(input1),
        extended_input1_shape.DimsData(),
        anet_runtime::micro::GetTensorData<int16_t>(input2),
        extended_input2_shape.DimsData());

    ANET_RUNTIME_ENSURE(context, err == 0);
  }
  return kAnetRuntimeOk;
}
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)

#if defined(INCLUDE_FLOAT_OPT) && (defined(HIFI4) || defined(HIFI5))
AnetRuntimeStatus EvalMulFloatHiFi(AnetRuntimeContext* context, AnetRuntimeNode* node,
                              AnetRuntimeMulParams* params, const OpDataMul* data,
                              const AnetRuntimeEvalTensor* input1,
                              const AnetRuntimeEvalTensor* input2,
                              AnetRuntimeEvalTensor* output) {
  anet_runtime::micro::ArithmeticParams op_params = {};
  op_params.float_activation_min = data->output_activation_min_f32;
  op_params.float_activation_max = data->output_activation_max_f32;

  int err;
  const RuntimeShape& input1_shape = anet_runtime::micro::GetTensorShape(input1);
  const RuntimeShape& input2_shape = anet_runtime::micro::GetTensorShape(input2);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  const int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);

  err = xa_nn_elm_mul_f32xf32_f32(anet_runtime::micro::GetTensorData<float>(output),
                                  anet_runtime::micro::GetTensorData<float>(input1),
                                  anet_runtime::micro::GetTensorData<float>(input2),
                                  flat_size);

  ANET_RUNTIME_ENSURE(context, err == 0);

  err = xa_nn_vec_activation_min_max_f32_f32(
      anet_runtime::micro::GetTensorData<float>(output),
      anet_runtime::micro::GetTensorData<float>(output),
      op_params.float_activation_min, op_params.float_activation_max,
      flat_size);

  ANET_RUNTIME_ENSURE(context, err == 0);
  return kAnetRuntimeOk;
}
#endif  // defined(INCLUDE_FLOAT_OPT) && (defined(HIFI4) || defined(HIFI5))

AnetRuntimeStatus MulEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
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

#if defined(INCLUDE_FLOAT_OPT) && (defined(HIFI4) || defined(HIFI5))
  bool need_broadcast = false;
  if (input1->type == kAnetRuntimeFloat32) {
    anet_runtime::micro::ArithmeticParams op_params = {};
    op_params.quantized_activation_min = data->output_activation_min;
    op_params.quantized_activation_max = data->output_activation_max;
    op_params.float_activation_max = data->output_activation_max_f32;
    op_params.input1_offset = -data->input1_zero_point;
    op_params.input2_offset = -data->input2_zero_point;
    op_params.output_offset = data->output_zero_point;
    op_params.output_multiplier = data->output_multiplier;
    op_params.output_shift = data->output_shift;

    need_broadcast = reference_ops::ProcessBroadcastShapes(
        anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorShape(input2), &op_params);
  }
#endif  // defined(INCLUDE_FLOAT_OPT) && (defined(HIFI4) || defined(HIFI5))

  switch (input1->type) {
    case kAnetRuntimeInt8:
    case kAnetRuntimeInt16:
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
      ANET_RUNTIME_ENSURE_OK(context, EvalMulQuantizedHiFi(context, node, data,
                                                      input1, input2, output));
#else
      ANET_RUNTIME_ENSURE_OK(context,
                        EvalMulQuantizedReference(context, node, data, input1,
                                                  input2, output));
#endif
      break;
    case kAnetRuntimeInt32:
      ANET_RUNTIME_ENSURE_OK(context,
                        EvalMulQuantizedReference(context, node, data, input1,
                                                  input2, output));
      break;
    case kAnetRuntimeFloat32:
#if defined(INCLUDE_FLOAT_OPT) && (defined(HIFI4) || defined(HIFI5))
      if (!need_broadcast) {
        ANET_RUNTIME_ENSURE_OK(context, EvalMulFloatHiFi(context, node, params, data,
                                                    input1, input2, output));
      } else {
        EvalMulFloatReference(context, node, params, data, input1, input2,
                              output);
      }
#else
      EvalMulFloatReference(context, node, params, data, input1, input2,
                            output);
#endif
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(input1->type), input1->type);
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_MUL() {
  return anet_runtime::micro::RegisterOp(MulInit, MulPrepare, MulEval);
}

}  // namespace micro
}  // namespace anet_runtime
