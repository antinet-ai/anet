#include "anet_runtime/micro/kernels/internal/reference/div.h"

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor1 = 0;
constexpr int kInputTensor2 = 1;
constexpr int kOutputTensor = 0;

struct OpDataDiv {
  // Parameters used in the quantized paths where the output is 8bit
  int32_t input1_zero_point;
  int32_t input2_zero_point;
  int32_t output_zero_point;
  int32_t output_activation_min;
  int32_t output_activation_max;

  // Parameters used in all quantized paths
  int32_t output_multiplier;
  int output_shift;
};

AnetRuntimeStatus CalculateOpDataDiv(AnetRuntimeContext* context, AnetRuntimeTensor* input1,
                                AnetRuntimeTensor* input2, AnetRuntimeTensor* output,
                                AnetRuntimeDivParams* params, OpDataDiv* data) {
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input1->type, input2->type);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input1->type, output->type);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckBroadcastOutputShape(context, input1, input2, output));

  if (output->type == kAnetRuntimeInt8) {
    ANET_RUNTIME_ENSURE_STATUS(CalculateActivationRangeQuantized(
        context, params->activation, output, &data->output_activation_min,
        &data->output_activation_max));
    const double real_multiplier = static_cast<double>(input1->params.scale) /
                                   (static_cast<double>(input2->params.scale) *
                                    static_cast<double>(output->params.scale));
    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(
        real_multiplier, &data->output_multiplier, &data->output_shift));
    data->input1_zero_point = input1->params.zero_point;
    data->input2_zero_point = input2->params.zero_point;
    data->output_zero_point = output->params.zero_point;
  }

  return kAnetRuntimeOk;
}

void* DivInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataDiv));
}

AnetRuntimeStatus DivPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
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

  OpDataDiv* data = static_cast<OpDataDiv*>(node->user_data);
  auto* params = reinterpret_cast<AnetRuntimeDivParams*>(node->builtin_data);

  ANET_RUNTIME_ENSURE_STATUS(
      CalculateOpDataDiv(context, input1, input2, output, params, data));

  if (output->type == kAnetRuntimeInt32) {
    // Only support int32 unquantized DIV for now.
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

template <typename T>
void EvalDiv(AnetRuntimeContext* context, AnetRuntimeNode* node, AnetRuntimeDivParams* params,
             const OpDataDiv* data, const AnetRuntimeEvalTensor* input1,
             const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output) {
  anet_runtime::micro::ArithmeticParams op_params = {};

#define ANET_RUNTIME_DIV(type, opname, data_type)                           \
  data_type output_activation_min, output_activation_max;              \
  CalculateActivationRange(params->activation, &output_activation_min, \
                           &output_activation_max);                    \
  SetActivationParams(output_activation_min, output_activation_max,    \
                      &op_params);                                     \
  type::opname(op_params, anet_runtime::micro::GetTensorShape(input1),       \
               anet_runtime::micro::GetTensorData<data_type>(input1),        \
               anet_runtime::micro::GetTensorShape(input2),                  \
               anet_runtime::micro::GetTensorData<data_type>(input2),        \
               anet_runtime::micro::GetTensorShape(output),                  \
               anet_runtime::micro::GetTensorData<data_type>(output))

  bool requires_broadcast = reference_ops::ProcessBroadcastShapes(
      anet_runtime::micro::GetTensorShape(input1),
      anet_runtime::micro::GetTensorShape(input2), &op_params);

  if (requires_broadcast) {
    ANET_RUNTIME_DIV(reference_ops, BroadcastDivSlow, T);
  } else {
    ANET_RUNTIME_DIV(reference_ops, Div, T);
  }
#undef ANET_RUNTIME_DIV
}

AnetRuntimeStatus EvalQuantized(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           AnetRuntimeDivParams* params, const OpDataDiv* data,
                           const AnetRuntimeEvalTensor* input1,
                           const AnetRuntimeEvalTensor* input2,
                           AnetRuntimeEvalTensor* output) {
  anet_runtime::micro::ArithmeticParams op_params = {};

#define ANET_RUNTIME_DIV(type, opname, dtype)                         \
  type::opname(op_params, anet_runtime::micro::GetTensorShape(input1), \
               anet_runtime::micro::GetTensorData<dtype>(input1),      \
               anet_runtime::micro::GetTensorShape(input2),            \
               anet_runtime::micro::GetTensorData<dtype>(input2),      \
               anet_runtime::micro::GetTensorShape(output),            \
               anet_runtime::micro::GetTensorData<dtype>(output))

  if (input1->type == kAnetRuntimeInt8 && input2->type == kAnetRuntimeInt8 &&
      output->type == kAnetRuntimeInt8) {
    SetActivationParams(data->output_activation_min,
                        data->output_activation_max, &op_params);
    op_params.input1_offset = -data->input1_zero_point;
    op_params.input2_offset = -data->input2_zero_point;
    op_params.output_offset = data->output_zero_point;
    op_params.output_multiplier = data->output_multiplier;
    op_params.output_shift = data->output_shift;

    bool requires_broadcast = reference_ops::ProcessBroadcastShapes(
        anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorShape(input2), &op_params);

    if (requires_broadcast) {
      ANET_RUNTIME_DIV(reference_ops, BroadcastDivSlow, int8_t);
    } else {
      ANET_RUNTIME_DIV(reference_ops, Div, int8_t);
    }
#undef ANET_RUNTIME_DIV
  } else {
    MicroPrintf("Unsupported combination of input and output types in DIV.");
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus DivEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = static_cast<AnetRuntimeDivParams*>(node->builtin_data);
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  auto* data = static_cast<OpDataDiv*>(node->user_data);

  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  if (output->type == kAnetRuntimeFloat32) {
    EvalDiv<float>(context, node, params, data, input1, input2, output);
  } else if (output->type == kAnetRuntimeInt32) {
    const int32_t* denominator_data =
        anet_runtime::micro::GetTensorData<int32_t>(input2);
    const int num_elements = anet_runtime::micro::GetTensorShape(input2).FlatSize();
    for (int i = 0; i < num_elements; ++i) {
      if (denominator_data[i] == 0) {
        return kAnetRuntimeError;
      }
    }
    EvalDiv<int32_t>(context, node, params, data, input1, input2, output);
  } else if (output->type == kAnetRuntimeInt8) {
    ANET_RUNTIME_ENSURE_OK(context, EvalQuantized(context, node, params, data,
                                             input1, input2, output));
  } else {
    MicroPrintf(
        "DIV only supports FLOAT32, INT32, quantized INT8 "
        "now, got type %s (%d).",
        AnetRuntimeTypeGetName(output->type), output->type);
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_DIV() {
  return anet_runtime::micro::RegisterOp(DivInit, DivPrepare, DivEval);
}

}  // namespace micro
}  // namespace anet_runtime
