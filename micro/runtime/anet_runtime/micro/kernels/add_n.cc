#include "anet_runtime/micro/kernels/internal/reference/add_n.h"

#include <cstdint>

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor0 = 0;
constexpr int kOutputTensor = 0;

constexpr int kAddNIntegerShift = 20;

// only used with INT8 tensors
struct OpData {
  int32_t output_activation_min;
  int32_t output_activation_max;
  int32_t input_offset;
  int32_t output_offset;
  int32_t input_multiplier;
  int32_t output_multiplier;
  int input_shift;
  int output_shift;
  int left_shift;
  int scratch_index;
};

AnetRuntimeStatus CalculateOpData(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  int num_inputs = NumInputs(node);
  ANET_RUNTIME_ENSURE(context, num_inputs >= 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input_tensor_first =
      micro_context->AllocateTempInputTensor(node, kInputTensor0);
  ANET_RUNTIME_ENSURE(context, input_tensor_first != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  // Check that all tensors have the same shape and type.
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, input_tensor_first->type);
  ANET_RUNTIME_ENSURE(context, HaveSameShapes(input_tensor_first, output));
  for (int i = kInputTensor0 + 1; i < num_inputs; ++i) {
    AnetRuntimeTensor* input = micro_context->AllocateTempInputTensor(node, i);
    ANET_RUNTIME_ENSURE(context, input != nullptr);
    ANET_RUNTIME_ENSURE(context, HaveSameShapes(input_tensor_first, input));
    ANET_RUNTIME_ENSURE_TYPES_EQ(context, input_tensor_first->type, input->type);

    // Check that all INT8 input tensors have the same zero-point and scale.
    if (input_tensor_first->type == kAnetRuntimeInt8) {
      ANET_RUNTIME_ENSURE(context, input_tensor_first->params.zero_point ==
                                  input->params.zero_point);
      ANET_RUNTIME_ENSURE(context,
                     input_tensor_first->params.scale == input->params.scale);
    }

    micro_context->DeallocateTempAnetRuntimeTensor(input);
  }

  if (output->type == kAnetRuntimeFloat32) {
    // Allocate scratch buffer space for pointer to each tensor's data
    // and store the scratch buffer index in the node's user_data
    int scratch_index;
    size_t scratch_size = sizeof(float*) * num_inputs;
    ANET_RUNTIME_ENSURE_OK(context, context->RequestScratchBufferInArena(
                                   context, scratch_size, &scratch_index));
    node->user_data =
        reinterpret_cast<void*>(static_cast<intptr_t>(scratch_index));
  } else if (output->type == kAnetRuntimeInt8) {
    node->user_data =
        context->AllocatePersistentBuffer(context, sizeof(OpData));
    OpData* data = static_cast<OpData*>(node->user_data);

    // Allocate scratch buffer space for pointer to each tensor's data
    // and store the scratch buffer index in OpData
    size_t scratch_size = sizeof(int8_t*) * num_inputs;
    ANET_RUNTIME_ENSURE_OK(
        context, context->RequestScratchBufferInArena(context, scratch_size,
                                                      &data->scratch_index));

    // 8bit -> 8bit general quantized path, with general rescalings
    data->input_offset = -input_tensor_first->params.zero_point;
    data->output_offset = output->params.zero_point;
    data->left_shift = kAddNIntegerShift;
    const double twice_max_input_scale =
        2 * static_cast<double>(input_tensor_first->params.scale);
    const double real_input_multiplier =
        static_cast<double>(input_tensor_first->params.scale) /
        twice_max_input_scale;
    const double real_output_multiplier =
        twice_max_input_scale /
        ((1 << data->left_shift) * static_cast<double>(output->params.scale));

    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierSmallerThanOneExp(
        real_input_multiplier, &data->input_multiplier, &data->input_shift));

    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierSmallerThanOneExp(
        real_output_multiplier, &data->output_multiplier, &data->output_shift));

    ANET_RUNTIME_ENSURE_STATUS(CalculateActivationRangeQuantized(
        context, kAnetRuntimeActNone, output, &data->output_activation_min,
        &data->output_activation_max));
  } else {
    MicroPrintf("ADD_N only supports FLOAT32 and INT8, got %s.",
                AnetRuntimeTypeGetName(output->type));
    return kAnetRuntimeError;
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input_tensor_first);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return CalculateOpData(context, node);
}

template <typename T>
inline const T** CopyInputsToScratchBuffer(AnetRuntimeContext* context,
                                           AnetRuntimeNode* node,
                                           const int scratch_index) {
  int num_inputs = NumInputs(node);
  void* scratch_buffer = context->GetScratchBuffer(context, scratch_index);
  const T** all_inputs = static_cast<decltype(all_inputs)>(scratch_buffer);
  for (int i = 0; i < num_inputs; i++) {
    const AnetRuntimeEvalTensor* next_input =
        anet_runtime::micro::GetEvalInput(context, node, kInputTensor0 + i);
    all_inputs[i] = anet_runtime::micro::GetTensorData<T>(next_input);
  }

  return all_inputs;
}

template <typename T>
void EvalAddN(AnetRuntimeContext* context, AnetRuntimeNode* node,
              AnetRuntimeEvalTensor* output) {
  int num_inputs = NumInputs(node);

  int scratch_index =
      static_cast<int>(reinterpret_cast<intptr_t>(node->user_data));
  const T** all_inputs =
      CopyInputsToScratchBuffer<T>(context, node, scratch_index);

  reference_ops::AddN<T>(anet_runtime::micro::GetTensorShape(output), num_inputs,
                         all_inputs, anet_runtime::micro::GetTensorData<T>(output));
}

template <typename T>
void EvalAddNQuantized(AnetRuntimeContext* context, AnetRuntimeNode* node,
                       AnetRuntimeEvalTensor* output) {
  int num_inputs = NumInputs(node);

  OpData* data = static_cast<OpData*>(node->user_data);
  const T** all_inputs =
      CopyInputsToScratchBuffer<T>(context, node, data->scratch_index);

  ArithmeticParams params;
  params.left_shift = data->left_shift;
  params.input1_offset = data->input_offset;
  params.input1_multiplier = data->input_multiplier;
  params.input1_shift = data->input_shift;
  params.output_offset = data->output_offset;
  params.output_multiplier = data->output_multiplier;
  params.output_shift = data->output_shift;
  SetActivationParams(data->output_activation_min, data->output_activation_max,
                      &params);

  reference_ops::AddN(params, anet_runtime::micro::GetTensorShape(output), num_inputs,
                      all_inputs, anet_runtime::micro::GetTensorData<T>(output));
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  if (output->type == kAnetRuntimeFloat32) {
    EvalAddN<float>(context, node, output);
  } else if (output->type == kAnetRuntimeInt8) {
    EvalAddNQuantized<int8_t>(context, node, output);
  } else {
    MicroPrintf("ADD_N only supports FLOAT32 and INT8, got %s.",
                AnetRuntimeTypeGetName(output->type));
    return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_ADD_N() {
  return anet_runtime::micro::RegisterOp(nullptr, Prepare, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
