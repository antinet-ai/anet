#include "anet_runtime/micro/kernels/sub.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/add.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/reference/sub.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
void* SubInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataSub));
}

AnetRuntimeStatus EvalSub(AnetRuntimeContext* context, AnetRuntimeNode* node,
                     AnetRuntimeSubParams* params, const OpDataSub* data,
                     const AnetRuntimeEvalTensor* input1,
                     const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output) {
  switch (output->type) {
    case kAnetRuntimeFloat32: {
      float output_activation_min, output_activation_max;
      CalculateActivationRange(params->activation, &output_activation_min,
                               &output_activation_max);
      anet_runtime::micro::ArithmeticParams op_params;
      SetActivationParams(output_activation_min, output_activation_max,
                          &op_params);
      if (data->requires_broadcast) {
        anet_runtime::micro::reference_ops::BroadcastSubSlow(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<float>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<float>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<float>(output));
      } else {
        anet_runtime::micro::reference_ops::SubWithActivation(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<float>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<float>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<float>(output));
      }
    } break;
    case kAnetRuntimeInt32: {
      int32_t output_activation_min, output_activation_max;
      CalculateActivationRange(params->activation, &output_activation_min,
                               &output_activation_max);
      anet_runtime::micro::ArithmeticParams op_params;
      SetActivationParams(output_activation_min, output_activation_max,
                          &op_params);
      if (data->requires_broadcast) {
        anet_runtime::micro::reference_ops::BroadcastSubSlow(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int32_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int32_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int32_t>(output));
      } else {
        anet_runtime::micro::reference_ops::SubWithActivation(
            op_params, anet_runtime::micro::GetTensorShape(input1),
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

AnetRuntimeStatus EvalSubQuantized(AnetRuntimeContext* context, AnetRuntimeNode* node,
                              AnetRuntimeSubParams* params, const OpDataSub* data,
                              const AnetRuntimeEvalTensor* input1,
                              const AnetRuntimeEvalTensor* input2,
                              AnetRuntimeEvalTensor* output) {
  anet_runtime::micro::ArithmeticParams op_params = {};
  op_params.left_shift = data->left_shift;
  op_params.input1_offset = data->input1_offset;
  op_params.input1_multiplier = data->input1_multiplier;
  op_params.input1_shift = data->input1_shift;
  op_params.input2_offset = data->input2_offset;
  op_params.input2_multiplier = data->input2_multiplier;
  op_params.input2_shift = data->input2_shift;
  op_params.output_offset = data->output_offset;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  SetActivationParams(data->output_activation_min, data->output_activation_max,
                      &op_params);
  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      anet_runtime::micro::GetTensorShape(input1),
      anet_runtime::micro::GetTensorShape(input2), &op_params);

  switch (output->type) {
    case kAnetRuntimeInt8: {
      if (need_broadcast) {
        anet_runtime::micro::reference_ops::BroadcastQuantSubSlow(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int8_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int8_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int8_t>(output));
      } else {
        anet_runtime::micro::reference_ops::Sub(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int8_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int8_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int8_t>(output));
      }
      break;
    }
    case kAnetRuntimeInt16: {
      if (need_broadcast) {
        anet_runtime::micro::reference_ops::BroadcastQuantSubSlow(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int16_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int16_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int16_t>(output));
      } else {
        anet_runtime::micro::reference_ops::Sub(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int16_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int16_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int16_t>(output));
      }
      break;
    }
    default:
      MicroPrintf("Quantized type %s not currently supported.",
                  AnetRuntimeTypeGetName(output->type));
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus SubEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<AnetRuntimeSubParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kSubInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kSubInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSubOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataSub& data = *(static_cast<const OpDataSub*>(node->user_data));

  if (output->type == kAnetRuntimeFloat32 || output->type == kAnetRuntimeInt32) {
    ANET_RUNTIME_ENSURE_OK(
        context, EvalSub(context, node, params, &data, input1, input2, output));
  } else if (output->type == kAnetRuntimeInt8 || output->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_OK(context, EvalSubQuantized(context, node, params, &data,
                                                input1, input2, output));
  } else {
    MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(output->type),
                output->type);
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

ANET_MICRO_RUNTIMERegistration Register_SUB() {
  return anet_runtime::micro::RegisterOp(SubInit, SubPrepare, SubEval);
}

}  // namespace micro
}  // namespace anet_runtime
