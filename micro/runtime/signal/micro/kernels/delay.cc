#include <stdint.h>

#include <limits>

#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_utils.h"
#include "signal/src/circular_buffer.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

// Indices into the init flexbuffer's vector.
// The parameter's name is in the comment that follows.
// Elements in the vectors are ordered alphabetically by parameter name.
constexpr int kDelayLengthIndex = 0;  // 'delay_length'

struct ANET_MICRO_RUNTIMESignalFrontendDelayParams {
  int32_t frame_size;
  int32_t delay_length;
  int32_t outer_dims;

  int8_t** state_buffers;
  anet_micro_runtime_signal::CircularBuffer** circular_buffers;
};

void* DelayInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  auto* params = static_cast<ANET_MICRO_RUNTIMESignalFrontendDelayParams*>(
      context->AllocatePersistentBuffer(context,
                                        sizeof(ANET_MICRO_RUNTIMESignalFrontendDelayParams)));

  if (params == nullptr) {
    return nullptr;
  }

  if (!FlexbufferHoldsVectorOf(reinterpret_cast<const uint8_t*>(buffer), length,
                               kDelayLengthIndex + 1)) {
    return nullptr;
  }
  FlexbufferWrapper fbw(reinterpret_cast<const uint8_t*>(buffer), length);
  params->delay_length = fbw.ElementAsInt32(kDelayLengthIndex);
  return params;
}

AnetRuntimeStatus DelayPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeInt16);

  auto* params =
      reinterpret_cast<ANET_MICRO_RUNTIMESignalFrontendDelayParams*>(node->user_data);

  ANET_RUNTIME_ENSURE(context, params != nullptr);

  ANET_RUNTIME_ENSURE(context, NumDimensions(input) >= 1);
  ANET_RUNTIME_ENSURE(context, NumElements(input) == NumElements(output));
  ANET_RUNTIME_ENSURE(context, params->delay_length >= 0);
  RuntimeShape input_shape = GetTensorShape(input);
  int innermost_dim = input_shape.Dims(input_shape.DimensionsCount() - 1);
  ANET_RUNTIME_ENSURE(context, innermost_dim > 0);
  // Each circular buffer holds one frame plus the delay, counted in an int.
  ANET_RUNTIME_ENSURE(
      context, static_cast<int64_t>(innermost_dim) + params->delay_length <=
                   std::numeric_limits<int32_t>::max());
  params->outer_dims = input_shape.FlatSize() / innermost_dim;
  params->frame_size = innermost_dim;

  params->state_buffers =
      static_cast<int8_t**>(context->AllocatePersistentBuffer(
          context, params->outer_dims * sizeof(int8_t*)));
  ANET_RUNTIME_ENSURE(context, params->state_buffers != nullptr);
  params->circular_buffers = static_cast<anet_micro_runtime_signal::CircularBuffer**>(
      context->AllocatePersistentBuffer(
          context, params->outer_dims * sizeof(anet_micro_runtime_signal::CircularBuffer*)));
  ANET_RUNTIME_ENSURE(context, params->circular_buffers != nullptr);

  for (int i = 0; i < params->outer_dims; i++) {
    size_t capacity = params->frame_size + params->delay_length;

    size_t state_size = anet_micro_runtime_signal::CircularBufferGetNeededMemory(capacity);
    params->state_buffers[i] =
        static_cast<int8_t*>(context->AllocatePersistentBuffer(
            context, state_size * sizeof(int8_t)));
    ANET_RUNTIME_ENSURE(context, params->state_buffers[i] != nullptr);
    params->circular_buffers[i] = anet_micro_runtime_signal::CircularBufferInit(
        capacity, params->state_buffers[i], state_size);
    anet_micro_runtime_signal::CircularBufferWriteZeros(params->circular_buffers[i],
                                          params->delay_length);
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus DelayEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<ANET_MICRO_RUNTIMESignalFrontendDelayParams*>(node->user_data);
  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output = micro::GetEvalOutput(context, node, kOutputTensor);

  const int16_t* input_data = micro::GetTensorData<int16_t>(input);
  int16_t* output_data = micro::GetTensorData<int16_t>(output);

  for (int dim_index = 0, sample_index = 0; dim_index < params->outer_dims;
       dim_index++, sample_index += params->frame_size) {
    anet_micro_runtime_signal::CircularBufferWrite(params->circular_buffers[dim_index],
                                     &input_data[sample_index],
                                     params->frame_size);
    anet_micro_runtime_signal::CircularBufferGet(params->circular_buffers[dim_index],
                                   params->frame_size,
                                   &output_data[sample_index]);
    anet_micro_runtime_signal::CircularBufferDiscard(params->circular_buffers[dim_index],
                                       params->frame_size);
  }
  return kAnetRuntimeOk;
}

void DelayReset(AnetRuntimeContext* context, void* buffer) {
  auto* params = static_cast<ANET_MICRO_RUNTIMESignalFrontendDelayParams*>(buffer);
  for (int i = 0; i < params->outer_dims; ++i) {
    anet_micro_runtime_signal::CircularBufferReset(params->circular_buffers[i]);
    anet_micro_runtime_signal::CircularBufferWriteZeros(params->circular_buffers[i],
                                          params->delay_length);
  }
}

}  // namespace

namespace anet_micro_runtime_signal {
ANET_MICRO_RUNTIMERegistration* Register_DELAY() {
  static ANET_MICRO_RUNTIMERegistration r = micro::RegisterOp(DelayInit, DelayPrepare,
                                                DelayEval, nullptr, DelayReset);
  return &r;
}
}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_DELAY;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
