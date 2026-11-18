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

struct DelayParams {
  int32_t frame_size = 0;
  int32_t delay_length = 0;
  int32_t outer_dims = 0;

  std::vector<std::vector<int8_t>> state_buffers;
  std::vector<anet_micro_runtime_signal::CircularBuffer*> circular_buffers;
};

void* Init(void* /*user_data*/, AnetRuntimeOpaqueContext* /*context*/,
           const char* buffer, size_t length) {
  auto* params = new DelayParams;
  const flexbuffers::Map m = GetFlexbufferMap(buffer, length);
  params->delay_length = m["delay_length"].AsInt32();
  return params;
}

AnetRuntimeStatus Prepare(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                     AnetRuntimeOpaqueNode* node) {
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueNodeNumberOfInputs(node), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueNodeNumberOfOutputs(node), 1);

  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, input != nullptr);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, output != nullptr);

  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                 kAnetRuntimeInt16);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 kAnetRuntimeInt16);

  auto* params = static_cast<DelayParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  ANET_RUNTIME_OPAQUE_ENSURE(context, params != nullptr);

  int num_dims = AnetRuntimeOpaqueTensorNumDims(input);
  ANET_RUNTIME_OPAQUE_ENSURE(context, num_dims >= 1);
  int innermost_dim = AnetRuntimeOpaqueTensorDim(input, num_dims - 1);
  params->outer_dims = GetFlatSize(input) / innermost_dim;
  params->frame_size = innermost_dim;

  params->state_buffers.resize(params->outer_dims);
  params->circular_buffers.resize(params->outer_dims, nullptr);
  for (int i = 0; i < params->outer_dims; ++i) {
    if (params->state_buffers[i].empty()) {
      size_t capacity = params->frame_size + params->delay_length;
      size_t state_size = anet_micro_runtime_signal::CircularBufferGetNeededMemory(capacity);
      params->state_buffers[i].resize(state_size);
      params->circular_buffers[i] = anet_micro_runtime_signal::CircularBufferInit(
          capacity, params->state_buffers[i].data(), state_size);
      anet_micro_runtime_signal::CircularBufferWriteZeros(params->circular_buffers[i],
                                            params->delay_length);
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  auto* params = static_cast<DelayParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);

  const int16_t* input_data = GetTensorData<int16_t>(input);
  int16_t* output_data = GetTensorData<int16_t>(output);

  for (int dim_index = 0, sample_index = 0; dim_index < params->outer_dims;
       ++dim_index, sample_index += params->frame_size) {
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

}  // namespace

AnetRuntimeOperator* CreateDelayOperator() {
  static AnetRuntimeOperator* op = MakeOperator(
      "SignalDelay", Init, DeleteParams<DelayParams>, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_DELAY() {
  static ::AnetRuntimeRegistration r =
      MakeRegistration("SignalDelay", CreateDelayOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
