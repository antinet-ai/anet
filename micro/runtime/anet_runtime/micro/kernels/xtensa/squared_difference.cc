#include "anet_runtime/micro/kernels/squared_difference.h"

#include <cstdint>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
AnetRuntimeStatus EvalQuantizedSquaredDifferenceInt8Hifi(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    const OpDataSquaredDifference* data, const AnetRuntimeEvalTensor* input1,
    const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output) {
  const ArithmeticParams& params = data->arithmetic_params;
  int err;
  const RuntimeShape extended_input1_shape =
      RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(input1));
  const RuntimeShape extended_input2_shape =
      RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(input2));
  const RuntimeShape extended_output_shape =
      RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(output));

  err = xa_nn_elm_squared_diff_broadcast_4D_asym8sxasym8s_asym8s(
      anet_runtime::micro::GetTensorData<int8_t>(output),
      extended_output_shape.DimsData(), params.output_offset,
      params.output_shift, params.output_multiplier,
      params.quantized_activation_min, params.quantized_activation_max,
      anet_runtime::micro::GetTensorData<int8_t>(input1),
      extended_input1_shape.DimsData(), params.input1_offset,
      params.input1_shift, params.input1_multiplier,
      anet_runtime::micro::GetTensorData<int8_t>(input2),
      extended_input2_shape.DimsData(), params.input2_offset,
      params.input2_shift, params.input2_multiplier, params.left_shift);
  ANET_RUNTIME_ENSURE(context, err == 0);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalQuantizedSquaredDifferenceInt16Hifi(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    const OpDataSquaredDifference* data, const AnetRuntimeEvalTensor* input1,
    const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output) {
  const ArithmeticParams& params = data->arithmetic_params;
  int err;
  const RuntimeShape extended_input1_shape =
      RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(input1));
  const RuntimeShape extended_input2_shape =
      RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(input2));
  const RuntimeShape extended_output_shape =
      RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(output));

  err = xa_nn_elm_squared_diff_broadcast_4D_sym16sxsym16s_sym16s(
      anet_runtime::micro::GetTensorData<int16_t>(output),
      extended_output_shape.DimsData(), params.output_shift,
      params.output_multiplier, params.quantized_activation_min,
      params.quantized_activation_max,
      anet_runtime::micro::GetTensorData<int16_t>(input1),
      extended_input1_shape.DimsData(), params.input1_shift,
      params.input1_multiplier, anet_runtime::micro::GetTensorData<int16_t>(input2),
      extended_input2_shape.DimsData(), params.input2_shift,
      params.input2_multiplier, params.left_shift);
  ANET_RUNTIME_ENSURE(context, err == 0);
  return kAnetRuntimeOk;
}
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)

AnetRuntimeStatus SquaredDifferenceEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataSquaredDifference* data =
      static_cast<const OpDataSquaredDifference*>(node->user_data);

  const AnetRuntimeEvalTensor* input1 = anet_runtime::micro::GetEvalInput(
      context, node, kSquaredDifferenceInputTensor1);
  const AnetRuntimeEvalTensor* input2 = anet_runtime::micro::GetEvalInput(
      context, node, kSquaredDifferenceInputTensor2);
  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(
      context, node, kSquaredDifferenceOutputTensor);

  if (output->type == kAnetRuntimeFloat32) {
    EvalSquaredDifferenceReference<float>(context, node, data, input1, input2,
                                          output);
  } else if (output->type == kAnetRuntimeInt32) {
    EvalSquaredDifferenceReference<int32_t>(context, node, data, input1, input2,
                                            output);
  } else if (output->type == kAnetRuntimeInt8) {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
    ANET_RUNTIME_ENSURE_OK(context,
                      EvalQuantizedSquaredDifferenceInt8Hifi(
                          context, node, data, input1, input2, output));
#else
    EvalQuantizedSquaredDifferenceReference<int8_t>(context, node, data, input1,
                                                    input2, output);
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  } else if (output->type == kAnetRuntimeInt16) {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
    ANET_RUNTIME_ENSURE_OK(context,
                      EvalQuantizedSquaredDifferenceInt16Hifi(
                          context, node, data, input1, input2, output));
#else
    EvalQuantizedSquaredDifferenceReference<int16_t>(context, node, data,
                                                     input1, input2, output);
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  } else {
    MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(output->type),
                output->type);
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SQUARED_DIFFERENCE() {
  return anet_runtime::micro::RegisterOp(SquaredDifferenceInitReference,
                                   SquaredDifferencePrepareReference,
                                   SquaredDifferenceEval);
}

}  // namespace micro
}  // namespace anet_runtime
