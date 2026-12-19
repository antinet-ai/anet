#include <stddef.h>
#include <stdint.h>

#include <vector>

#include "flatbuffers/flexbuffers.h"
#include "signal/lite/kernels/kernel_util.h"
#include "signal/lite/kernels/signal_ops.h"
#include "signal/src/circular_buffer.h"
#include "anet_runtime/c/c_api_opaque.h"
#include "anet_runtime/c/common.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
namespace lite {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;
constexpr int kOutputValidTensor = 1;

struct StackerParams {
  int32_t num_channels = 0;
  int32_t stacker_left_context = 0;
  int32_t stacker_right_context = 0;
  int32_t stacker_step = 0;

  size_t buffer_size = 0;
  size_t step_size = 0;
  bool stacker_has_first_frame = false;

  std::vector<int8_t> state;
  anet_micro_runtime_signal::CircularBuffer* circular_buffer = nullptr;
};

void* Init(void* /*user_data*/, AnetRuntimeOpaqueContext* /*context*/,
           const char* buffer, size_t length) {
  auto* params = new StackerParams;
  const flexbuffers::Map m = GetFlexbufferMap(buffer, length);
  params->num_channels = m["num_channels"].AsInt32();
  params->stacker_left_context = m["stacker_left_context"].AsInt32();
  params->stacker_right_context = m["stacker_right_context"].AsInt32();
  params->stacker_step = m["stacker_step"].AsInt32();

  params->buffer_size =
      static_cast<size_t>(params->num_channels) *
      (params->stacker_left_context + params->stacker_right_context + 1);
  params->step_size =
      static_cast<size_t>(params->num_channels) * params->stacker_step;
  params->stacker_has_first_frame = false;

  size_t state_size =
      anet_micro_runtime_signal::CircularBufferGetNeededMemory(params->buffer_size);
  params->state.resize(state_size);
  params->circular_buffer = anet_micro_runtime_signal::CircularBufferInit(
      params->buffer_size, params->state.data(), state_size);
  return params;
}

AnetRuntimeStatus Prepare(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                     AnetRuntimeOpaqueNode* node) {
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueNodeNumberOfInputs(node), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueNodeNumberOfOutputs(node), 2);

  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, input != nullptr);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, output != nullptr);
  AnetRuntimeOpaqueTensor* output_valid =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputValidTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, output_valid != nullptr);

  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(input), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(output), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(output_valid), 0);

  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                 kAnetRuntimeInt16);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 kAnetRuntimeInt16);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output_valid),
                                 kAnetRuntimeBool);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  auto* params = static_cast<StackerParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  ANET_RUNTIME_OPAQUE_ENSURE(context, params != nullptr);

  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);
  AnetRuntimeOpaqueTensor* output_valid =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputValidTensor);

  const int16_t* input_data = GetTensorData<int16_t>(input);
  anet_micro_runtime_signal::CircularBufferWrite(params->circular_buffer, input_data,
                                   params->num_channels);

  // The first frame is replicated an extra left_context times to pad.
  if (!params->stacker_has_first_frame) {
    anet_micro_runtime_signal::CircularBufferExtend(params->circular_buffer,
                                      params->num_channels,
                                      params->stacker_left_context);
    params->stacker_has_first_frame = true;
  }

  int16_t* output_data = GetTensorData<int16_t>(output);
  bool* output_valid_data = GetTensorData<bool>(output_valid);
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

}  // namespace

AnetRuntimeOperator* CreateStackerOperator() {
  static AnetRuntimeOperator* op = MakeOperator(
      "SignalStacker", Init, DeleteParams<StackerParams>, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_STACKER() {
  static ::AnetRuntimeRegistration r =
      MakeRegistration("SignalStacker", CreateStackerOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
