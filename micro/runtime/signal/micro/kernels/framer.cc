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
constexpr int kFrameSizeIndex = 0;  // 'frame_size'
constexpr int kFrameStepIndex = 1;  // 'frame_step'
constexpr int kPrefillIndex = 2;    // 'prefill'

struct ANET_MICRO_RUNTIMESignalFramerParams {
  int32_t frame_size;
  int32_t frame_step;
  int32_t outer_dims;
  int32_t n_frames;
  bool prefill;

  int8_t** state_buffers;
  anet_runtime::anet_micro_runtime_signal::CircularBuffer** circular_buffers;
};

void FramerResetState(ANET_MICRO_RUNTIMESignalFramerParams* params) {
  for (int i = 0; i < params->outer_dims; ++i) {
    anet_runtime::anet_micro_runtime_signal::CircularBufferReset(params->circular_buffers[i]);
    if (params->prefill) {
      anet_runtime::anet_micro_runtime_signal::CircularBufferWriteZeros(
          params->circular_buffers[i], params->frame_size - params->frame_step);
    }
  }
}

void* FramerInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  const uint8_t* buffer_t = reinterpret_cast<const uint8_t*>(buffer);

  auto* params =
      static_cast<ANET_MICRO_RUNTIMESignalFramerParams*>(context->AllocatePersistentBuffer(
          context, sizeof(ANET_MICRO_RUNTIMESignalFramerParams)));

  if (params == nullptr) {
    return nullptr;
  }

  if (!anet_runtime::FlexbufferHoldsVectorOf(buffer_t, length,
                                             kPrefillIndex + 1)) {
    return nullptr;
  }
  anet_runtime::FlexbufferWrapper fbw(buffer_t, length);
  params->frame_size = fbw.ElementAsInt32(kFrameSizeIndex);
  params->frame_step = fbw.ElementAsInt32(kFrameStepIndex);
  params->prefill = fbw.ElementAsBool(kPrefillIndex);
  return params;
}

AnetRuntimeStatus FramerPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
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

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input) + 1, NumDimensions(output));
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output_valid), 0);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output_valid->type, kAnetRuntimeBool);

  auto* params = reinterpret_cast<ANET_MICRO_RUNTIMESignalFramerParams*>(node->user_data);
  ANET_RUNTIME_ENSURE(context, params != nullptr);
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) >= 1);
  ANET_RUNTIME_ENSURE(context,
                      params->frame_size > 0 && params->frame_step > 0);
  // Prefill writes frame_size - frame_step zeros, and the buffer capacity
  // below is computed in an int.
  ANET_RUNTIME_ENSURE(
      context, !params->prefill || params->frame_size >= params->frame_step);
  ANET_RUNTIME_ENSURE(
      context, static_cast<int64_t>(params->frame_size) + params->frame_step <=
                   std::numeric_limits<int32_t>::max());

  RuntimeShape input_shape = GetTensorShape(input);
  int innermost_dim = input_shape.Dims(input_shape.DimensionsCount() - 1);
  ANET_RUNTIME_ENSURE(context, innermost_dim >= params->frame_step);
  ANET_RUNTIME_ENSURE_EQ(context, innermost_dim % params->frame_step, 0);
  params->outer_dims = input_shape.FlatSize() / innermost_dim;
  params->n_frames = innermost_dim / params->frame_step;
  // Each frame of frame_size samples is written to the output.
  ANET_RUNTIME_ENSURE(context, NumElements(output) ==
                                   static_cast<int64_t>(params->outer_dims) *
                                       params->n_frames * params->frame_size);

  params->state_buffers =
      static_cast<int8_t**>(context->AllocatePersistentBuffer(
          context, params->outer_dims * sizeof(int8_t*)));
  params->circular_buffers = static_cast<anet_runtime::anet_micro_runtime_signal::CircularBuffer**>(
      context->AllocatePersistentBuffer(
          context,
          params->outer_dims * sizeof(anet_runtime::anet_micro_runtime_signal::CircularBuffer*)));
  ANET_RUNTIME_ENSURE(context, params->state_buffers != nullptr);
  ANET_RUNTIME_ENSURE(context, params->circular_buffers != nullptr);
  for (int i = 0; i < params->outer_dims; i++) {
    // Calculate the capacity of the circular buffer. Round up the frame size to
    // a multiple of frame step. Saves memory relative to the simpler frame_size
    // + frame_step. For example: step_size = 160, frame_size = 400 capacity =
    // 480 vs. step_size + frame_size = 560
    size_t capacity = (params->frame_size + params->frame_step - 1) /
                      params->frame_step * params->frame_step;

    size_t state_size =
        anet_runtime::anet_micro_runtime_signal::CircularBufferGetNeededMemory(capacity);
    params->state_buffers[i] =
        static_cast<int8_t*>(context->AllocatePersistentBuffer(
            context, state_size * sizeof(int8_t)));
    ANET_RUNTIME_ENSURE(context, params->state_buffers[i] != nullptr);
    params->circular_buffers[i] = anet_runtime::anet_micro_runtime_signal::CircularBufferInit(
        capacity, params->state_buffers[i], state_size);
  }

  FramerResetState(params);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(output_valid);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus FramerEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<ANET_MICRO_RUNTIMESignalFramerParams*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  AnetRuntimeEvalTensor* output_valid =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputValidTensor);

  const int16_t* input_data = anet_runtime::micro::GetTensorData<int16_t>(input);
  int16_t* output_data = anet_runtime::micro::GetTensorData<int16_t>(output);
  bool* output_valid_data = anet_runtime::micro::GetTensorData<bool>(output_valid);
  *output_valid_data = true;

  for (int i = 0; i < params->outer_dims; i++) {
    for (int frame = 0; frame < params->n_frames; frame++) {
      int input_idx = (i * params->n_frames + frame) * params->frame_step;
      int output_idx = (i * params->n_frames + frame) * params->frame_size;
      anet_runtime::anet_micro_runtime_signal::CircularBufferWrite(params->circular_buffers[i],
                                               &input_data[input_idx],
                                               params->frame_step);

      if (anet_runtime::anet_micro_runtime_signal::CircularBufferAvailable(
              params->circular_buffers[i]) >=
          static_cast<size_t>(params->frame_size)) {
        anet_runtime::anet_micro_runtime_signal::CircularBufferGet(params->circular_buffers[i],
                                               params->frame_size,
                                               &output_data[output_idx]);
        anet_runtime::anet_micro_runtime_signal::CircularBufferDiscard(params->circular_buffers[i],
                                                   params->frame_step);
      } else {
        *output_valid_data = false;
      }
    }
  }

  return kAnetRuntimeOk;
}

void FramerReset(AnetRuntimeContext* context, void* buffer) {
  FramerResetState(static_cast<ANET_MICRO_RUNTIMESignalFramerParams*>(buffer));
}

}  // namespace

namespace anet_micro_runtime_signal {
// TODO(b/286250473): remove namespace once de-duped libraries above
ANET_MICRO_RUNTIMERegistration* Register_FRAMER() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      FramerInit, FramerPrepare, FramerEval, nullptr, FramerReset);
  return &r;
}
}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_FRAMER;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
