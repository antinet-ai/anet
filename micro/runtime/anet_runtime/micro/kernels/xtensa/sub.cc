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
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
void* SubInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataSub));
}

void EvalSub(AnetRuntimeContext* context, AnetRuntimeNode* node, AnetRuntimeSubParams* params,
             const OpDataSub* data, const AnetRuntimeEvalTensor* input1,
             const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output) {
  float output_activation_min, output_activation_max;
  CalculateActivationRange(params->activation, &output_activation_min,
                           &output_activation_max);
  anet_runtime::micro::ArithmeticParams op_params;
  SetActivationParams(output_activation_min, output_activation_max, &op_params);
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
}

AnetRuntimeStatus EvalSubQuantized(AnetRuntimeContext* context, AnetRuntimeNode* node,
                              AnetRuntimeSubParams* params, const OpDataSub* data,
                              const AnetRuntimeEvalTensor* input1,
                              const AnetRuntimeEvalTensor* input2,
                              AnetRuntimeEvalTensor* output) {
  anet_runtime::micro::ArithmeticParams op_params;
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
  // TODO(b/259724572): vision_p6 and hifi code path is getting very confusing.
  // Let's separate them into two different files.
#if !(defined(HIFI3) || defined(HIFI4) || defined(HIFI5))
  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      anet_runtime::micro::GetTensorShape(input1),
      anet_runtime::micro::GetTensorShape(input2), &op_params);
#endif  // !(defined(HIFI3) || defined(HIFI4))

  switch (output->type) {
    case kAnetRuntimeInt8: {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      int err;
      const RuntimeShape extended_input1_shape =
          RuntimeShape::ExtendedShape(5, anet_runtime::micro::GetTensorShape(input1));
      const RuntimeShape extended_input2_shape =
          RuntimeShape::ExtendedShape(5, anet_runtime::micro::GetTensorShape(input2));
      const RuntimeShape extended_output_shape =
          RuntimeShape::ExtendedShape(5, anet_runtime::micro::GetTensorShape(output));
      const int* input1_dims = extended_input1_shape.DimsData();
      const int* input2_dims = extended_input2_shape.DimsData();
      const int* output_dims = extended_output_shape.DimsData();
      // TODO(b/259724572): Refactor the following block of code.
      int b;
      int inp1_off = 0;
      int out_off;
      out_off =
          output_dims[1] * output_dims[2] * output_dims[3] * output_dims[4];
      if (input1_dims[0] > 1) {
        inp1_off =
            input1_dims[1] * input1_dims[2] * input1_dims[3] * input1_dims[4];
      }

      for (b = 0; b < output_dims[0]; b++) {
        err = xa_nn_elm_sub_broadcast_4D_asym8sxasym8s_asym8s(
            anet_runtime::micro::GetTensorData<int8_t>(output) + b * out_off,
            output_dims + 1, op_params.output_offset, op_params.output_shift,
            op_params.output_multiplier, op_params.quantized_activation_min,
            op_params.quantized_activation_max,
            anet_runtime::micro::GetTensorData<int8_t>(input1) + b * inp1_off,
            input1_dims + 1, op_params.input1_offset, op_params.input1_shift,
            op_params.input1_multiplier,
            anet_runtime::micro::GetTensorData<int8_t>(input2), input2_dims + 1,
            op_params.input2_offset, op_params.input2_shift,
            op_params.input2_multiplier, op_params.left_shift);

        ANET_RUNTIME_ENSURE(context, err == 0);
      }
#else   // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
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
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      break;
    }
    case kAnetRuntimeInt16: {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      int err;
      const RuntimeShape extended_input1_shape =
          RuntimeShape::ExtendedShape(5, anet_runtime::micro::GetTensorShape(input1));
      const RuntimeShape extended_input2_shape =
          RuntimeShape::ExtendedShape(5, anet_runtime::micro::GetTensorShape(input2));
      const RuntimeShape extended_output_shape =
          RuntimeShape::ExtendedShape(5, anet_runtime::micro::GetTensorShape(output));
      const int* input1_dims = extended_input1_shape.DimsData();
      const int* input2_dims = extended_input2_shape.DimsData();
      const int* output_dims = extended_output_shape.DimsData();
      int b;
      int inp1_off = 0;
      int out_off;
      out_off =
          output_dims[1] * output_dims[2] * output_dims[3] * output_dims[4];
      if (input1_dims[0] > 1) {
        inp1_off =
            input1_dims[1] * input1_dims[2] * input1_dims[3] * input1_dims[4];
      }

      for (b = 0; b < output_dims[0]; b++) {
        err = xa_nn_elm_sub_broadcast_4D_asym16sxasym16s_asym16s(
            anet_runtime::micro::GetTensorData<int16_t>(output) + b * out_off,
            output_dims + 1, op_params.output_offset, op_params.output_shift,
            op_params.output_multiplier, op_params.quantized_activation_min,
            op_params.quantized_activation_max,
            anet_runtime::micro::GetTensorData<int16_t>(input1) + b * inp1_off,
            input1_dims + 1, op_params.input1_offset, op_params.input1_shift,
            op_params.input1_multiplier,
            anet_runtime::micro::GetTensorData<int16_t>(input2), input2_dims + 1,
            op_params.input2_offset, op_params.input2_shift,
            op_params.input2_multiplier, op_params.left_shift);

        ANET_RUNTIME_ENSURE(context, err == 0);
      }
#else   // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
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
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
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

  if (output->type == kAnetRuntimeFloat32) {
    EvalSub(context, node, params, &data, input1, input2, output);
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
