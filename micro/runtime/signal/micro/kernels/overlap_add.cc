#include "signal/src/overlap_add.h"

#include <stdint.h>

#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/portable_type_to_anet_runtimetype.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

// Indices into the init flexbuffer's vector.
// The parameter's name is in the comment that follows.
// Elements in the vectors are ordered alphabetically by parameter name.
// 'T' is added implicitly by the reference framework framework when the type is resolved
// during graph construction.
// constexpr int kTypeIndex = 0;  // 'T' (unused)
constexpr int kFrameStepIndex = 1;  // 'frame_step'

template <typename T>
struct ANET_MICRO_RUNTIMESignalOverlapAddParams {
  int32_t frame_size;
  int32_t frame_step;
  int32_t outer_dims;
  int32_t n_frames;
  AnetRuntimeType type;
  T** state_buffers;
};

template <typename T>
void OverlapAddResetState(ANET_MICRO_RUNTIMESignalOverlapAddParams<T>* params) {
  for (int i = 0; i < params->outer_dims; i++) {
    memset(params->state_buffers[i], 0, sizeof(T) * params->frame_size);
  }
}

template <typename T>
void* OverlapAddInit(AnetRuntimeContext* context, const char* buffer,
                     size_t length) {
  const uint8_t* buffer_t = reinterpret_cast<const uint8_t*>(buffer);

  auto* params = static_cast<ANET_MICRO_RUNTIMESignalOverlapAddParams<T>*>(
      context->AllocatePersistentBuffer(context,
                                        sizeof(ANET_MICRO_RUNTIMESignalOverlapAddParams<T>)));

  if (params == nullptr) {
    return nullptr;
  }

  anet_runtime::FlexbufferWrapper fbw(buffer_t, length);
  params->type = typeToAnetRuntimeType<T>();
  params->frame_step = fbw.ElementAsInt32(kFrameStepIndex);
  return params;
}

template <typename T, AnetRuntimeType AnetRuntimeTypeEnum>
AnetRuntimeStatus OverlapAddPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), NumDimensions(output) + 1);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, AnetRuntimeTypeEnum);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, AnetRuntimeTypeEnum);

  auto* params =
      reinterpret_cast<ANET_MICRO_RUNTIMESignalOverlapAddParams<T>*>(node->user_data);
  RuntimeShape input_shape = GetTensorShape(input);
  RuntimeShape output_shape = GetTensorShape(output);
  ANET_RUNTIME_ENSURE(context, input_shape.DimensionsCount() >= 2);
  ANET_RUNTIME_ENSURE_EQ(context, input_shape.DimensionsCount(),
                    output_shape.DimensionsCount() + 1);

  params->frame_size = input_shape.Dims(input_shape.DimensionsCount() - 1);
  params->n_frames = input_shape.Dims(input_shape.DimensionsCount() - 2);
  ANET_RUNTIME_ENSURE(context, params->frame_size > 0 && params->n_frames > 0);
  // OverlapAdd emits frame_step samples of each frame_size frame.
  ANET_RUNTIME_ENSURE(context, params->frame_step > 0 &&
                                   params->frame_step <= params->frame_size);
  params->outer_dims =
      input_shape.FlatSize() / (params->frame_size * params->n_frames);
  ANET_RUNTIME_ENSURE(context, NumElements(output) ==
                                   static_cast<int64_t>(params->outer_dims) *
                                       params->n_frames * params->frame_step);
  params->state_buffers = static_cast<T**>(context->AllocatePersistentBuffer(
      context, params->outer_dims * sizeof(T*)));
  ANET_RUNTIME_ENSURE(context, params->state_buffers != nullptr);
  ANET_RUNTIME_ENSURE(context, params != nullptr);

  for (int i = 0; i < params->outer_dims; i++) {
    params->state_buffers[i] =
        static_cast<T*>(context->AllocatePersistentBuffer(
            context, params->frame_size * sizeof(T)));
    ANET_RUNTIME_ENSURE(context, params->state_buffers[i] != nullptr);
  }
  OverlapAddResetState(params);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

template <typename T>
AnetRuntimeStatus OverlapAddEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<ANET_MICRO_RUNTIMESignalOverlapAddParams<T>*>(node->user_data);
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  const T* input_data = anet_runtime::micro::GetTensorData<T>(input);
  T* output_data = anet_runtime::micro::GetTensorData<T>(output);
  for (int i = 0; i < params->outer_dims; i++) {
    T* buffer = params->state_buffers[i];
    for (int frame = 0; frame < params->n_frames; frame++) {
      int input_index = (i * params->n_frames + frame) * params->frame_size;
      int output_index = (i * params->n_frames + frame) * params->frame_step;
      ::anet_micro_runtime_signal::OverlapAdd(&input_data[input_index], buffer,
                                params->frame_size, &output_data[output_index],
                                params->frame_step);
    }
  }
  return kAnetRuntimeOk;
}

template <typename T>
void OverlapAddReset(AnetRuntimeContext* context, void* buffer) {
  OverlapAddResetState(static_cast<ANET_MICRO_RUNTIMESignalOverlapAddParams<T>*>(buffer));
}

void* OverlapAddInitAll(AnetRuntimeContext* context, const char* buffer,
                        size_t length) {
  const uint8_t* buffer_t = reinterpret_cast<const uint8_t*>(buffer);
  if (!anet_runtime::FlexbufferHoldsVectorOf(buffer_t, length,
                                             kFrameStepIndex + 1)) {
    return nullptr;
  }
  const flexbuffers::Map& m = flexbuffers::GetRoot(buffer_t, length).AsMap();
  auto tensor_type = static_cast<anet_runtime::TensorType>(m["T"].AsInt32());

  switch (tensor_type) {
    case TensorType_INT16: {
      return OverlapAddInit<int16_t>(context, buffer, length);
    }
    case TensorType_FLOAT32: {
      return OverlapAddInit<float>(context, buffer, length);
    }
    default:
      return nullptr;
  }
}

AnetRuntimeStatus OverlapAddPrepareAll(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<ANET_MICRO_RUNTIMESignalOverlapAddParams<void>*>(node->user_data);
  ANET_RUNTIME_ENSURE(context, params != nullptr);

  switch (params->type) {
    case kAnetRuntimeInt16: {
      return OverlapAddPrepare<int16_t, kAnetRuntimeInt16>(context, node);
    }
    case kAnetRuntimeFloat32: {
      return OverlapAddPrepare<float, kAnetRuntimeFloat32>(context, node);
    }
    default:
      return kAnetRuntimeError;
  }
}

AnetRuntimeStatus OverlapAddEvalAll(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<ANET_MICRO_RUNTIMESignalOverlapAddParams<void>*>(node->user_data);

  switch (params->type) {
    case kAnetRuntimeInt16: {
      return OverlapAddEval<int16_t>(context, node);
    }
    case kAnetRuntimeFloat32: {
      return OverlapAddEval<float>(context, node);
    }
    default:
      return kAnetRuntimeError;
  }
}

void OverlapAddResetAll(AnetRuntimeContext* context, void* buffer) {
  auto* params = reinterpret_cast<ANET_MICRO_RUNTIMESignalOverlapAddParams<void>*>(buffer);

  switch (params->type) {
    case kAnetRuntimeInt16: {
      OverlapAddReset<int16_t>(context, buffer);
      break;
    }
    case kAnetRuntimeFloat32: {
      OverlapAddReset<float>(context, buffer);
      break;
    }
    default:
      break;
  }
}

}  // namespace

namespace anet_micro_runtime_signal {
ANET_MICRO_RUNTIMERegistration* Register_OVERLAP_ADD() {
  static ANET_MICRO_RUNTIMERegistration r =
      anet_runtime::micro::RegisterOp(OverlapAddInitAll, OverlapAddPrepareAll,
                                OverlapAddEvalAll, nullptr, OverlapAddResetAll);
  return &r;
}

ANET_MICRO_RUNTIMERegistration* Register_OVERLAP_ADD_FLOAT() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      OverlapAddInit<float>, OverlapAddPrepare<float, kAnetRuntimeFloat32>,
      OverlapAddEval<float>, nullptr, OverlapAddReset<float>);
  return &r;
}

ANET_MICRO_RUNTIMERegistration* Register_OVERLAP_ADD_INT16() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      OverlapAddInit<int16_t>, OverlapAddPrepare<int16_t, kAnetRuntimeInt16>,
      OverlapAddEval<int16_t>, nullptr, OverlapAddReset<int16_t>);
  return &r;
}
}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_OVERLAP_ADD;
using micro::anet_micro_runtime_signal::Register_OVERLAP_ADD_FLOAT;
using micro::anet_micro_runtime_signal::Register_OVERLAP_ADD_INT16;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
