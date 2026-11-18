#include "anet_runtime/micro/kernels/internal/reference/add.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/add.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/add.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_add.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_OK(context, AddPrepare(context, node));

#if defined(VISION_P6)
  ANET_RUNTIME_ENSURE_OK(context, AddPrepareVision(context, node));
#endif  // VISION_P6
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalAdd(AnetRuntimeContext* context, AnetRuntimeNode* node,
                     AnetRuntimeAddParams* params, const OpDataAdd* data,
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
                              AnetRuntimeAddParams* params, const OpDataAdd* data,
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
#if !(defined(HIFI3) || defined(HIFI4) || defined(HIFI5))
  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      anet_runtime::micro::GetTensorShape(input1),
      anet_runtime::micro::GetTensorShape(input2), &op_params);
#endif  // !defined(HIFI3) && !defined(HIFI4) && !defined(HIFI5)

  switch (output->type) {
    case kAnetRuntimeInt8: {
#if defined(VISION_P6)
      const auto& op_data =
          *(reinterpret_cast<XtensaAddOpData*>(node->user_data));
      AddEvalQuantizedVision(context, node, *params, op_data, input1, input2,
                             output);
#elif defined(HIFI3) || defined(HIFI4) || defined(HIFI5)  // defined(VISION_P6)
      int err;
      const RuntimeShape extended_input1_shape =
          RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(input1));
      const RuntimeShape extended_input2_shape =
          RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(input2));
      const RuntimeShape extended_output_shape =
          RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(output));

      err = xa_nn_elm_add_broadcast_4D_asym8sxasym8s_asym8s(
          anet_runtime::micro::GetTensorData<int8_t>(output),
          extended_output_shape.DimsData(), op_params.output_offset,
          op_params.output_shift, op_params.output_multiplier,
          op_params.quantized_activation_min,
          op_params.quantized_activation_max,
          anet_runtime::micro::GetTensorData<int8_t>(input1),
          extended_input1_shape.DimsData(), op_params.input1_offset,
          op_params.input1_shift, op_params.input1_multiplier,
          anet_runtime::micro::GetTensorData<int8_t>(input2),
          extended_input2_shape.DimsData(), op_params.input2_offset,
          op_params.input2_shift, op_params.input2_multiplier,
          op_params.left_shift);

      ANET_RUNTIME_ENSURE(context, err == 0);
#else                                                     // defined(VISION_P6)
      if (need_broadcast) {
        reference_integer_ops::BroadcastAdd4DSlow(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int8_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int8_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int8_t>(output));
      } else {
        reference_integer_ops::Add(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int8_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int8_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int8_t>(output));
      }
#endif                                                    // defined(VISION_P6)
      break;
    }
    case kAnetRuntimeInt16: {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      int err;
      const RuntimeShape extended_input1_shape =
          RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(input1));
      const RuntimeShape extended_input2_shape =
          RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(input2));
      const RuntimeShape extended_output_shape =
          RuntimeShape::ExtendedShape(4, anet_runtime::micro::GetTensorShape(output));

      err = xa_nn_elm_add_broadcast_4D_asym16sxasym16s_asym16s(
          anet_runtime::micro::GetTensorData<int16_t>(output),
          extended_output_shape.DimsData(), op_params.output_offset,
          op_params.output_shift, op_params.output_multiplier,
          op_params.quantized_activation_min,
          op_params.quantized_activation_max,
          anet_runtime::micro::GetTensorData<int16_t>(input1),
          extended_input1_shape.DimsData(), op_params.input1_offset,
          op_params.input1_shift, op_params.input1_multiplier,
          anet_runtime::micro::GetTensorData<int16_t>(input2),
          extended_input2_shape.DimsData(), op_params.input2_offset,
          op_params.input2_shift, op_params.input2_multiplier,
          op_params.left_shift);

      ANET_RUNTIME_ENSURE(context, err == 0);
#else   // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      if (need_broadcast) {
        reference_ops::BroadcastAdd4DSlow(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int16_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int16_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int16_t>(output));
      } else {
        reference_ops::Add(op_params, anet_runtime::micro::GetTensorShape(input1),
                           anet_runtime::micro::GetTensorData<int16_t>(input1),
                           anet_runtime::micro::GetTensorShape(input2),
                           anet_runtime::micro::GetTensorData<int16_t>(input2),
                           anet_runtime::micro::GetTensorShape(output),
                           anet_runtime::micro::GetTensorData<int16_t>(output),
                           false);
      }
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      break;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(output->type), output->type);
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

void* AddInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  void* data;
#if defined(VISION_P6)
  data = context->AllocatePersistentBuffer(context, sizeof(XtensaAddOpData));
  if (InitXtensaContext()) {
    return nullptr;
  }
#else
  data = context->AllocatePersistentBuffer(context, sizeof(OpDataAdd));
#endif  // defined(VISION_P6)
  return data;
}

AnetRuntimeStatus AddEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<AnetRuntimeAddParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataAdd* data = static_cast<const OpDataAdd*>(node->user_data);

  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kAddInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kAddInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kAddOutputTensor);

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

ANET_MICRO_RUNTIMERegistration Register_ADD() {
  return anet_runtime::micro::RegisterOp(AddInit, Prepare, AddEval);
}

}  // namespace micro
}  // namespace anet_runtime
