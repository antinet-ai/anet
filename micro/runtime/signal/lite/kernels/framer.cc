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

struct FramerParams {
  int32_t frame_size = 0;
  int32_t frame_step = 0;
  int32_t outer_dims = 0;
  int32_t n_frames = 0;
  bool prefill = false;

  std::vector<std::vector<int8_t>> state_buffers;
  std::vector<anet_micro_runtime_signal::CircularBuffer*> circular_buffers;
};

void* Init(void* /*user_data*/, AnetRuntimeOpaqueContext* /*context*/,
           const char* buffer, size_t length) {
  auto* params = new FramerParams;
  const flexbuffers::Map m = GetFlexbufferMap(buffer, length);
  params->frame_size = m["frame_size"].AsInt32();
  params->frame_step = m["frame_step"].AsInt32();
  params->prefill = m["prefill"].AsBool();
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

  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(input) + 1,
                           AnetRuntimeOpaqueTensorNumDims(output));
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(output_valid), 0);

  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                 kAnetRuntimeInt16);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 kAnetRuntimeInt16);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output_valid),
                                 kAnetRuntimeBool);

  auto* params = static_cast<FramerParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  int num_dims = AnetRuntimeOpaqueTensorNumDims(input);
  ANET_RUNTIME_OPAQUE_ENSURE(context, num_dims >= 1);
  int innermost_dim = AnetRuntimeOpaqueTensorDim(input, num_dims - 1);
  ANET_RUNTIME_OPAQUE_ENSURE(context, innermost_dim >= params->frame_step);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, innermost_dim % params->frame_step, 0);
  params->outer_dims = GetFlatSize(input) / innermost_dim;
  params->n_frames = innermost_dim / params->frame_step;

  params->state_buffers.resize(params->outer_dims);
  params->circular_buffers.resize(params->outer_dims, nullptr);
  for (int i = 0; i < params->outer_dims; ++i) {
    if (params->state_buffers[i].empty()) {
      size_t capacity =
          static_cast<size_t>((params->frame_size + params->frame_step - 1) /
                              params->frame_step) *
          params->frame_step;
      size_t state_size = anet_micro_runtime_signal::CircularBufferGetNeededMemory(capacity);
      params->state_buffers[i].resize(state_size);
      params->circular_buffers[i] = anet_micro_runtime_signal::CircularBufferInit(
          capacity, params->state_buffers[i].data(), state_size);
      if (params->prefill) {
        anet_micro_runtime_signal::CircularBufferWriteZeros(
            params->circular_buffers[i],
            params->frame_size - params->frame_step);
      }
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  auto* params = static_cast<FramerParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);
  AnetRuntimeOpaqueTensor* output_valid =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputValidTensor);

  const int16_t* input_data = GetTensorData<int16_t>(input);
  int16_t* output_data = GetTensorData<int16_t>(output);
  bool* output_valid_data = GetTensorData<bool>(output_valid);
  *output_valid_data = true;

  for (int i = 0; i < params->outer_dims; ++i) {
    for (int frame = 0; frame < params->n_frames; ++frame) {
      int input_idx = (i * params->n_frames + frame) * params->frame_step;
      int output_idx = (i * params->n_frames + frame) * params->frame_size;
      anet_micro_runtime_signal::CircularBufferWrite(params->circular_buffers[i],
                                       &input_data[input_idx],
                                       params->frame_step);

      if (anet_micro_runtime_signal::CircularBufferAvailable(params->circular_buffers[i]) >=
          static_cast<size_t>(params->frame_size)) {
        anet_micro_runtime_signal::CircularBufferGet(params->circular_buffers[i],
                                       params->frame_size,
                                       &output_data[output_idx]);
        anet_micro_runtime_signal::CircularBufferDiscard(params->circular_buffers[i],
                                           params->frame_step);
      } else {
        *output_valid_data = false;
      }
    }
  }
  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeOperator* CreateFramerOperator() {
  static AnetRuntimeOperator* op = MakeOperator(
      "SignalFramer", Init, DeleteParams<FramerParams>, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_FRAMER() {
  static ::AnetRuntimeRegistration r =
      MakeRegistration("SignalFramer", CreateFramerOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
