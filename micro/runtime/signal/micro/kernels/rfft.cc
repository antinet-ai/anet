#include "signal/src/rfft.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "signal/micro/kernels/rfft.h"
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
constexpr int kFftLengthIndex = 1;  // 'fft_length'

template <typename T>
struct AnetRuntimeAudioFrontendRfftParams {
  int32_t fft_length;
  int32_t input_size;
  int32_t input_length;
  int32_t output_length;
  AnetRuntimeType fft_type;
  T* work_area;
  int scratch_buffer_index;
  int8_t* state;
};

// The FFT state is sized and built by KissFFT, which refuses an odd or
// non-positive length (leaving no state behind) and counts in an int.
bool FftLengthIsSupported(int32_t fft_length) {
  return fft_length > 0 && fft_length % 2 == 0 && fft_length <= (1 << 30);
}

template <typename T, size_t (*get_needed_memory_func)(int32_t),
          void* (*init_func)(int32_t, void*, size_t)>
void* RfftInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  const uint8_t* buffer_t = reinterpret_cast<const uint8_t*>(buffer);
  auto* params = static_cast<AnetRuntimeAudioFrontendRfftParams<T>*>(
      context->AllocatePersistentBuffer(
          context, sizeof(AnetRuntimeAudioFrontendRfftParams<T>)));
  if (params == nullptr) {
    return nullptr;
  }

  anet_runtime::FlexbufferWrapper fbw(buffer_t, length);
  params->fft_length = fbw.ElementAsInt32(kFftLengthIndex);
  params->fft_type = typeToAnetRuntimeType<T>();
  if (!FftLengthIsSupported(params->fft_length)) {
    return nullptr;
  }

  size_t state_size = (*get_needed_memory_func)(params->fft_length);
  params->state = static_cast<int8_t*>(
      context->AllocatePersistentBuffer(context, state_size * sizeof(int8_t)));
  if (params->state == nullptr ||
      (*init_func)(params->fft_length, params->state, state_size) == nullptr) {
    return nullptr;
  }
  return params;
}

template <typename T, AnetRuntimeType AnetRuntimeTypeEnum>
AnetRuntimeStatus RfftPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), NumDimensions(output));

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, AnetRuntimeTypeEnum);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, AnetRuntimeTypeEnum);

  auto* params =
      reinterpret_cast<AnetRuntimeAudioFrontendRfftParams<T>*>(node->user_data);
  RuntimeShape input_shape = GetTensorShape(input);
  RuntimeShape output_shape = GetTensorShape(output);
  ANET_RUNTIME_ENSURE(context, input_shape.DimensionsCount() >= 1);
  params->input_length = input_shape.Dims(input_shape.DimensionsCount() - 1);
  params->input_size = input_shape.FlatSize();
  // Divide by 2 because output is complex.
  const int output_last_dimension =
      output_shape.Dims(output_shape.DimensionsCount() - 1);
  ANET_RUNTIME_ENSURE_EQ(context, output_last_dimension % 2, 0);
  params->output_length = output_last_dimension / 2;

  ANET_RUNTIME_ENSURE(context, params->input_length > 0);
  ANET_RUNTIME_ENSURE(context, params->input_length <= params->fft_length);
  // Each input row becomes fft_length / 2 + 1 complex values in its own row.
  ANET_RUNTIME_ENSURE_EQ(context, params->output_length,
                         params->fft_length / 2 + 1);
  ANET_RUNTIME_ENSURE(
      context, NumElements(output) == static_cast<int64_t>(params->input_size) /
                                          params->input_length *
                                          output_last_dimension);

  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, params->fft_length * sizeof(T), &params->scratch_buffer_index));
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

template <typename T, void (*apply_func)(void*, const T* input, Complex<T>*)>
AnetRuntimeStatus RfftEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<AnetRuntimeAudioFrontendRfftParams<T>*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);

  const T* input_data = anet_runtime::micro::GetTensorData<T>(input);

  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  Complex<T>* output_data = anet_runtime::micro::GetTensorData<Complex<T>>(output);

  T* work_area = static_cast<T*>(
      context->GetScratchBuffer(context, params->scratch_buffer_index));

  for (int input_idx = 0, output_idx = 0; input_idx < params->input_size;
       input_idx += params->input_length, output_idx += params->output_length) {
    memcpy(work_area, &input_data[input_idx], sizeof(T) * params->input_length);
    // Zero pad input to FFT length
    memset(&work_area[params->input_length], 0,
           sizeof(T) * (params->fft_length - params->input_length));

    (*apply_func)(params->state, work_area, &output_data[output_idx]);
  }
  return kAnetRuntimeOk;
}

void* RfftInitAll(AnetRuntimeContext* context, const char* buffer, size_t length) {
  const uint8_t* buffer_t = reinterpret_cast<const uint8_t*>(buffer);
  if (!anet_runtime::FlexbufferHoldsVectorOf(buffer_t, length,
                                             kFftLengthIndex + 1)) {
    return nullptr;
  }
  const flexbuffers::Map& m = flexbuffers::GetRoot(buffer_t, length).AsMap();
  auto tensor_type = static_cast<anet_runtime::TensorType>(m["T"].AsInt32());

  switch (tensor_type) {
    case TensorType_INT16: {
      return RfftInit<int16_t, ::anet_micro_runtime_signal::RfftInt16GetNeededMemory,
                      ::anet_micro_runtime_signal::RfftInt16Init>(context, buffer, length);
    }
    case TensorType_INT32: {
      return RfftInit<int32_t, ::anet_micro_runtime_signal::RfftInt32GetNeededMemory,
                      ::anet_micro_runtime_signal::RfftInt32Init>(context, buffer, length);
    }
    case TensorType_FLOAT32: {
      return RfftInit<float, ::anet_micro_runtime_signal::RfftFloatGetNeededMemory,
                      ::anet_micro_runtime_signal::RfftFloatInit>(context, buffer, length);
    }
    default:
      return nullptr;
  }
}

AnetRuntimeStatus RfftPrepareAll(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<AnetRuntimeAudioFrontendRfftParams<void>*>(node->user_data);
  ANET_RUNTIME_ENSURE(context, params != nullptr);

  switch (params->fft_type) {
    case kAnetRuntimeInt16: {
      return RfftPrepare<int16_t, kAnetRuntimeInt16>(context, node);
    }
    case kAnetRuntimeInt32: {
      return RfftPrepare<int32_t, kAnetRuntimeInt32>(context, node);
    }
    case kAnetRuntimeFloat32: {
      return RfftPrepare<float, kAnetRuntimeFloat32>(context, node);
    }
    default:
      return kAnetRuntimeError;
  }
}

AnetRuntimeStatus RfftEvalAll(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<AnetRuntimeAudioFrontendRfftParams<void>*>(node->user_data);

  switch (params->fft_type) {
    case kAnetRuntimeInt16: {
      return RfftEval<int16_t, ::anet_micro_runtime_signal::RfftInt16Apply>(context, node);
    }
    case kAnetRuntimeInt32: {
      return RfftEval<int32_t, ::anet_micro_runtime_signal::RfftInt32Apply>(context, node);
    }
    case kAnetRuntimeFloat32: {
      return RfftEval<float, ::anet_micro_runtime_signal::RfftFloatApply>(context, node);
    }
    default:
      return kAnetRuntimeError;
  }
}
}  // namespace

// TODO(b/286250473): remove namespace once de-duped libraries
namespace anet_micro_runtime_signal {

ANET_MICRO_RUNTIMERegistration* Register_RFFT() {
  static ANET_MICRO_RUNTIMERegistration r =
      anet_runtime::micro::RegisterOp(RfftInitAll, RfftPrepareAll, RfftEvalAll);
  return &r;
}

ANET_MICRO_RUNTIMERegistration* Register_RFFT_FLOAT() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      RfftInit<float, ::anet_micro_runtime_signal::RfftFloatGetNeededMemory,
               ::anet_micro_runtime_signal::RfftFloatInit>,
      RfftPrepare<float, kAnetRuntimeFloat32>,
      RfftEval<float, ::anet_micro_runtime_signal::RfftFloatApply>);
  return &r;
}

ANET_MICRO_RUNTIMERegistration* Register_RFFT_INT16() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      RfftInit<int16_t, ::anet_micro_runtime_signal::RfftInt16GetNeededMemory,
               ::anet_micro_runtime_signal::RfftInt16Init>,
      RfftPrepare<int16_t, kAnetRuntimeInt16>,
      RfftEval<int16_t, ::anet_micro_runtime_signal::RfftInt16Apply>);
  return &r;
}

ANET_MICRO_RUNTIMERegistration* Register_RFFT_INT32() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      RfftInit<int32_t, ::anet_micro_runtime_signal::RfftInt32GetNeededMemory,
               ::anet_micro_runtime_signal::RfftInt32Init>,
      RfftPrepare<int32_t, kAnetRuntimeInt32>,
      RfftEval<int32_t, ::anet_micro_runtime_signal::RfftInt32Apply>);
  return &r;
}

}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_RFFT;
using micro::anet_micro_runtime_signal::Register_RFFT_FLOAT;
using micro::anet_micro_runtime_signal::Register_RFFT_INT16;
using micro::anet_micro_runtime_signal::Register_RFFT_INT32;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
