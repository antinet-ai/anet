#include <stdint.h>

#include <limits>

#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_utils.h"
#include "signal/src/circular_buffer.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;
constexpr int kOutputValidTensor = 1;

// Indices into the init flexbuffer's vector.
// The parameter's name is in the comment that follows.
// Elements in the vectors are ordered alphabetically by parameter name.
constexpr int kNumChannelsIndex = 0;          // 'num_channels'
constexpr int kStackerLeftContextIndex = 1;   // 'stacker_left_context'
constexpr int kStackerRightContextIndex = 2;  // 'stacker_right_context'
constexpr int kStackerStepIndex = 3;          // 'stacker_step'

struct ANET_MICRO_RUNTIMESignalStackerParams {
  int32_t num_channels;
  int32_t stacker_left_context;
  int32_t stacker_right_context;
  int32_t stacker_step;

  size_t buffer_size;
  size_t step_size;
  bool stacker_has_first_frame;

  int8_t* state;
  anet_micro_runtime_signal::CircularBuffer* circular_buffer;
};

void* StackerInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  const uint8_t* buffer_t = reinterpret_cast<const uint8_t*>(buffer);

  auto* params =
      static_cast<ANET_MICRO_RUNTIMESignalStackerParams*>(context->AllocatePersistentBuffer(
          context, sizeof(ANET_MICRO_RUNTIMESignalStackerParams)));
  if (params == nullptr) {
    return nullptr;
  }

  if (!anet_runtime::FlexbufferHoldsVectorOf(buffer_t, length,
                                             kStackerStepIndex + 1)) {
    return nullptr;
  }
  anet_runtime::FlexbufferWrapper fbw(buffer_t, length);
  params->num_channels = fbw.ElementAsInt32(kNumChannelsIndex);
  params->stacker_left_context = fbw.ElementAsInt32(kStackerLeftContextIndex);
  params->stacker_right_context = fbw.ElementAsInt32(kStackerRightContextIndex);
  params->stacker_step = fbw.ElementAsInt32(kStackerStepIndex);

  // Every evaluation writes num_channels samples and, once the window is
  // full, discards stacker_step frames of them, so the circular buffer stays
  // within its capacity only when 1 <= stacker_step <= the window length.
  // Init cannot report an error, so it returns no parameters and Prepare
  // refuses the node.
  const int64_t window_frames =
      static_cast<int64_t>(params->stacker_left_context) +
      params->stacker_right_context + 1;
  if (params->num_channels <= 0 || params->stacker_left_context < 0 ||
      params->stacker_right_context < 0 || params->stacker_step < 1 ||
      params->stacker_step > window_frames ||
      params->num_channels * window_frames >
          std::numeric_limits<int32_t>::max()) {
    return nullptr;
  }

  params->buffer_size =
      params->num_channels *
      (params->stacker_left_context + params->stacker_right_context + 1);
  params->step_size = params->num_channels * params->stacker_step;
  params->stacker_has_first_frame = false;

  size_t state_size =
      anet_micro_runtime_signal::CircularBufferGetNeededMemory(params->buffer_size);
  params->state = static_cast<int8_t*>(
      context->AllocatePersistentBuffer(context, sizeof(int8_t) * state_size));

  if (params->state == nullptr) {
    return nullptr;
  }

  params->circular_buffer = anet_micro_runtime_signal::CircularBufferInit(
      params->buffer_size, params->state, state_size);
  return params;
}

AnetRuntimeStatus StackerPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 2);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* output_valid =
      micro_context->AllocateTempOutputTensor(node, kOutputValidTensor);
  ANET_RUNTIME_ENSURE(context, output_valid != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output_valid), 0);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output_valid->type, kAnetRuntimeBool);

  const auto* params =
      static_cast<const ANET_MICRO_RUNTIMESignalStackerParams*>(
          node->user_data);
  ANET_RUNTIME_ENSURE(context, params != nullptr);
  ANET_RUNTIME_ENSURE(context, NumElements(input) == params->num_channels);
  ANET_RUNTIME_ENSURE(context, NumElements(output) ==
                                   static_cast<int64_t>(params->buffer_size));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(output_valid);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus StackerEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<ANET_MICRO_RUNTIMESignalStackerParams*>(node->user_data);
  ANET_RUNTIME_ENSURE(context, params != nullptr);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  AnetRuntimeEvalTensor* output_valid =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputValidTensor);

  const int16_t* input_data = anet_runtime::micro::GetTensorData<int16_t>(input);

  anet_micro_runtime_signal::CircularBufferWrite(params->circular_buffer, input_data,
                                   params->num_channels);

  // The first frame is replicated an extra left_context times to pad.
  if (params->stacker_has_first_frame == false) {
    anet_micro_runtime_signal::CircularBufferExtend(params->circular_buffer,
                                      params->num_channels,
                                      params->stacker_left_context);
    params->stacker_has_first_frame = true;
  }

  int16_t* output_data = anet_runtime::micro::GetTensorData<int16_t>(output);
  bool* output_valid_data = anet_runtime::micro::GetTensorData<bool>(output_valid);
  if (anet_micro_runtime_signal::CircularBufferAvailable(params->circular_buffer) >=
      params->buffer_size) {
    anet_micro_runtime_signal::CircularBufferGet(params->circular_buffer, params->buffer_size,
                                   output_data);
    anet_micro_runtime_signal::CircularBufferDiscard(params->circular_buffer,
                                       params->step_size);
    *output_valid_data = true;
  } else {
    *output_valid_data = false;
  }
  return kAnetRuntimeOk;
}

void StackerReset(AnetRuntimeContext* context, void* buffer) {
  auto* params = static_cast<ANET_MICRO_RUNTIMESignalStackerParams*>(buffer);
  anet_micro_runtime_signal::CircularBufferReset(params->circular_buffer);
  params->stacker_has_first_frame = false;
}

}  // namespace

namespace anet_micro_runtime_signal {
ANET_MICRO_RUNTIMERegistration* Register_STACKER() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      StackerInit, StackerPrepare, StackerEval, /*Free*/ nullptr, StackerReset);
  return &r;
}
}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_STACKER;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
