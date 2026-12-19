#include "signal/src/overlap_add.h"

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "flatbuffers/flexbuffers.h"
#include "signal/lite/kernels/kernel_util.h"
#include "signal/lite/kernels/signal_ops.h"
#include "anet_runtime/c/c_api_opaque.h"
#include "anet_runtime/c/common.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
namespace lite {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

struct OverlapAddParams {
  int32_t frame_size = 0;
  int32_t frame_step = 0;
  int32_t outer_dims = 0;
  int32_t n_frames = 0;
  AnetRuntimeType type = kAnetRuntimeNoType;
  std::vector<std::vector<int8_t>> state_buffers;
};

template <typename T>
void PrepareStateBuffers(OverlapAddParams* params) {
  params->state_buffers.resize(params->outer_dims);
  for (int i = 0; i < params->outer_dims; ++i) {
    if (params->state_buffers[i].empty()) {
      params->state_buffers[i].assign(sizeof(T) * params->frame_size, 0);
    }
  }
}

template <typename T>
void EvalOverlapAdd(OverlapAddParams* params, const AnetRuntimeOpaqueTensor* input,
                    AnetRuntimeOpaqueTensor* output) {
  const T* input_data = GetTensorData<T>(input);
  T* output_data = GetTensorData<T>(output);
  for (int i = 0; i < params->outer_dims; ++i) {
    T* buffer = reinterpret_cast<T*>(params->state_buffers[i].data());
    for (int frame = 0; frame < params->n_frames; ++frame) {
      int input_index = (i * params->n_frames + frame) * params->frame_size;
      int output_index = (i * params->n_frames + frame) * params->frame_step;
      ::anet_micro_runtime_signal::OverlapAdd(&input_data[input_index], buffer,
                                params->frame_size, &output_data[output_index],
                                params->frame_step);
    }
  }
}

void* Init(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
           const char* buffer, size_t length) {
  std::unique_ptr<OverlapAddParams> params(new OverlapAddParams);
  const flexbuffers::Map m = GetFlexbufferMap(buffer, length);
  params->frame_step = m["frame_step"].AsInt32();
  int32_t tensor_type = m["T"].AsInt32();
  switch (tensor_type) {
    case kTensorTypeFloat32:
      params->type = kAnetRuntimeFloat32;
      break;
    case kTensorTypeInt16:
      params->type = kAnetRuntimeInt16;
      break;
    default:
      ANET_RUNTIME_OPAQUE_KERNEL_LOG(
          context,
          "Input type %d is currently not supported by SignalOverlapAdd.",
          tensor_type);
      return nullptr;
  }
  return params.release();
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

  auto* params =
      static_cast<OverlapAddParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  ANET_RUNTIME_OPAQUE_ENSURE(context, params != nullptr);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                 params->type);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 params->type);

  int input_dims = AnetRuntimeOpaqueTensorNumDims(input);
  int output_dims = AnetRuntimeOpaqueTensorNumDims(output);
  ANET_RUNTIME_OPAQUE_ENSURE(context, input_dims >= 2);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, input_dims, output_dims + 1);

  params->frame_size = AnetRuntimeOpaqueTensorDim(input, input_dims - 1);
  params->n_frames = AnetRuntimeOpaqueTensorDim(input, input_dims - 2);
  params->outer_dims =
      GetFlatSize(input) / (params->frame_size * params->n_frames);

  if (params->type == kAnetRuntimeFloat32) {
    PrepareStateBuffers<float>(params);
  } else {
    PrepareStateBuffers<int16_t>(params);
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  auto* params =
      static_cast<OverlapAddParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);

  if (params->type == kAnetRuntimeFloat32) {
    EvalOverlapAdd<float>(params, input, output);
  } else {
    EvalOverlapAdd<int16_t>(params, input, output);
  }
  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeOperator* CreateOverlapAddOperator() {
  static AnetRuntimeOperator* op = MakeOperator(
      "SignalOverlapAdd", Init, DeleteParams<OverlapAddParams>, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_OVERLAP_ADD() {
  static ::AnetRuntimeRegistration r =
      MakeRegistration("SignalOverlapAdd", CreateOverlapAddOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
