#include "anet_runtime/micro/kernels/internal/reference/add.h"

#include "anet_runtime/micro/c/builtin_op_data.h"
#include "anet_runtime/micro/c/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/add.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/op_macros.h"
#include "anet_runtime/micro/kernels/add.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_log.h"

#include <esp_timer.h>

#if ESP_NN
#include <esp_nn.h>
#endif

long long add_total_time = 0;

namespace anet_runtime {
namespace micro {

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
  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      anet_runtime::micro::GetTensorShape(input1),
      anet_runtime::micro::GetTensorShape(input2), &op_params);

  switch (output->type) {
    case kAnetRuntimeInt8: {
      if (need_broadcast) {
        reference_integer_ops::BroadcastAdd4DSlow(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int8_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int8_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int8_t>(output));
      } else {
#if ESP_NN
        const int8_t *input1_data = anet_runtime::micro::GetTensorData<int8_t>(input1);
        const int8_t *input2_data = anet_runtime::micro::GetTensorData<int8_t>(input2);
        int8_t *out_data = anet_runtime::micro::GetTensorData<int8_t>(output);

        esp_nn_add_elementwise_s8(input1_data,
                                  input2_data,
                                  data->input1_offset,
                                  data->input2_offset,
                                  data->input1_multiplier,
                                  data->input2_multiplier,
                                  data->input1_shift,
                                  data->input2_shift,
                                  data->left_shift,
                                  out_data,
                                  data->output_offset,
                                  data->output_multiplier,
                                  data->output_shift,
                                  data->output_activation_min,
                                  data->output_activation_max,
                                  MatchingElementsSize(anet_runtime::micro::GetTensorShape(input1),
                                                       anet_runtime::micro::GetTensorShape(input2),
                                                       anet_runtime::micro::GetTensorShape(output))
                                  );
#else
        reference_integer_ops::Add(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int8_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int8_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int8_t>(output));
#endif
      }
      break;
    }
    case kAnetRuntimeInt16: {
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
  ANET_RUNTIME_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpDataAdd));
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

  long long start_time = esp_timer_get_time();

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
  add_total_time += esp_timer_get_time() - start_time;

  return kAnetRuntimeOk;
}

ANET_MICRO_RUNTIMERegistration Register_ADD() {
  return anet_runtime::micro::RegisterOp(AddInit, AddPrepare, AddEval);
}

}  // namespace micro
}  // namespace anet_runtime
