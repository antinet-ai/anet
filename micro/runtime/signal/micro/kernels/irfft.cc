#include "signal/src/irfft.h"

#include <math.h>
#include <stddef.h>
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
constexpr int kFftLengthIndex = 1;  // 'fft_length'

struct AnetRuntimeAudioFrontendIrfftParams {
  int32_t fft_length;
  int32_t input_size;
  int32_t input_length;
  int32_t output_length;
  AnetRuntimeType fft_type;
  int8_t* state;
};

// The FFT state is sized and built by KissFFT, which refuses an odd or
// non-positive length (leaving no state behind) and counts in an int.
bool FftLengthIsSupported(int32_t fft_length) {
  return fft_length > 0 && fft_length % 2 == 0 && fft_length <= (1 << 30);
}

template <typename T, size_t (*get_needed_memory_func)(int32_t),
          void* (*init_func)(int32_t, void*, size_t)>
void* IrfftInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  auto* params = static_cast<AnetRuntimeAudioFrontendIrfftParams*>(
      context->AllocatePersistentBuffer(
          context, sizeof(AnetRuntimeAudioFrontendIrfftParams)));

  if (params == nullptr) {
    return nullptr;
  }

  anet_runtime::FlexbufferWrapper fbw(reinterpret_cast<const uint8_t*>(buffer),
                                length);
  params->fft_length = fbw.ElementAsInt32(kFftLengthIndex);
  params->fft_type = typeToAnetRuntimeType<T>();
  if (!FftLengthIsSupported(params->fft_length)) {
    return nullptr;
  }

  size_t state_size = (*get_needed_memory_func)(params->fft_length);
  params->state = reinterpret_cast<int8_t*>(
      context->AllocatePersistentBuffer(context, state_size * sizeof(int8_t)));

  if (params->state == nullptr) {
    return nullptr;
  }

  if ((*init_func)(params->fft_length, params->state, state_size) == nullptr) {
    return nullptr;
  }
  return params;
}

template <AnetRuntimeType AnetRuntimeTypeEnum>
AnetRuntimeStatus IrfftPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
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
      reinterpret_cast<AnetRuntimeAudioFrontendIrfftParams*>(node->user_data);
  RuntimeShape input_shape = GetTensorShape(input);
  RuntimeShape output_shape = GetTensorShape(output);
  ANET_RUNTIME_ENSURE(context, input_shape.DimensionsCount() >= 1);
  // Divide by 2 because input is complex.
  const int input_last_dimension =
      input_shape.Dims(input_shape.DimensionsCount() - 1);
  ANET_RUNTIME_ENSURE_EQ(context, input_last_dimension % 2, 0);
  params->input_length = input_last_dimension / 2;
  params->input_size = input_shape.FlatSize() / 2;
  params->output_length = output_shape.Dims(output_shape.DimensionsCount() - 1);
  // Each row of fft_length / 2 + 1 complex values becomes fft_length real
  // values in its own row.
  ANET_RUNTIME_ENSURE_EQ(context, params->input_length,
                         params->fft_length / 2 + 1);
  ANET_RUNTIME_ENSURE_EQ(context, params->output_length, params->fft_length);
  ANET_RUNTIME_ENSURE(
      context, NumElements(output) == static_cast<int64_t>(params->input_size) /
                                          params->input_length *
                                          params->output_length);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

template <typename T, void (*apply_func)(void*, const Complex<T>* input, T*)>
AnetRuntimeStatus IrfftEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<AnetRuntimeAudioFrontendIrfftParams*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  const Complex<T>* input_data =
      anet_runtime::micro::GetTensorData<Complex<T>>(input);
  T* output_data = anet_runtime::micro::GetTensorData<T>(output);
  for (int input_idx = 0, output_idx = 0; input_idx < params->input_size;
       input_idx += params->input_length, output_idx += params->output_length) {
    (*apply_func)(params->state, &input_data[input_idx],
                  &output_data[output_idx]);
  }
  return kAnetRuntimeOk;
}

void* IrfftInitAll(AnetRuntimeContext* context, const char* buffer, size_t length) {
  const uint8_t* buffer_t = reinterpret_cast<const uint8_t*>(buffer);
  if (!anet_runtime::FlexbufferHoldsVectorOf(buffer_t, length,
                                             kFftLengthIndex + 1)) {
    return nullptr;
  }
  const flexbuffers::Map& m = flexbuffers::GetRoot(buffer_t, length).AsMap();
  auto tensor_type = static_cast<anet_runtime::TensorType>(m["T"].AsInt32());

  switch (tensor_type) {
    case TensorType_INT16: {
      return IrfftInit<int16_t,
                       ::anet_runtime::anet_micro_runtime_signal::IrfftInt16GetNeededMemory,
                       ::anet_runtime::anet_micro_runtime_signal::IrfftInt16Init>(context, buffer,
                                                              length);
    }
    case TensorType_INT32: {
      return IrfftInit<int32_t,
                       ::anet_runtime::anet_micro_runtime_signal::IrfftInt32GetNeededMemory,
                       ::anet_runtime::anet_micro_runtime_signal::IrfftInt32Init>(context, buffer,
                                                              length);
    }
    case TensorType_FLOAT32: {
      return IrfftInit<float, ::anet_runtime::anet_micro_runtime_signal::IrfftFloatGetNeededMemory,
                       ::anet_runtime::anet_micro_runtime_signal::IrfftFloatInit>(context, buffer,
                                                              length);
    }
    default:
      return nullptr;
  }
}

AnetRuntimeStatus IrfftPrepareAll(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<AnetRuntimeAudioFrontendIrfftParams*>(node->user_data);
  ANET_RUNTIME_ENSURE(context, params != nullptr);

  switch (params->fft_type) {
    case kAnetRuntimeInt16: {
      return IrfftPrepare<kAnetRuntimeInt16>(context, node);
    }
    case kAnetRuntimeInt32: {
      return IrfftPrepare<kAnetRuntimeInt32>(context, node);
    }
    case kAnetRuntimeFloat32: {
      return IrfftPrepare<kAnetRuntimeFloat32>(context, node);
    }
    default:
      return kAnetRuntimeError;
  }
}

AnetRuntimeStatus IrfftEvalAll(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<AnetRuntimeAudioFrontendIrfftParams*>(node->user_data);

  switch (params->fft_type) {
    case kAnetRuntimeInt16: {
      return IrfftEval<int16_t, ::anet_runtime::anet_micro_runtime_signal::IrfftInt16Apply>(context,
                                                                        node);
    }
    case kAnetRuntimeInt32: {
      return IrfftEval<int32_t, ::anet_runtime::anet_micro_runtime_signal::IrfftInt32Apply>(context,
                                                                        node);
    }
    case kAnetRuntimeFloat32: {
      return IrfftEval<float, ::anet_runtime::anet_micro_runtime_signal::IrfftFloatApply>(context,
                                                                      node);
    }
    default:
      return kAnetRuntimeError;
  }
}

}  // namespace

// TODO(b/286250473): remove namespace once de-duped libraries
namespace anet_micro_runtime_signal {

ANET_MICRO_RUNTIMERegistration* Register_IRFFT() {
  static ANET_MICRO_RUNTIMERegistration r =
      anet_runtime::micro::RegisterOp(IrfftInitAll, IrfftPrepareAll, IrfftEvalAll);
  return &r;
}

ANET_MICRO_RUNTIMERegistration* Register_IRFFT_FLOAT() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      IrfftInit<float, ::anet_runtime::anet_micro_runtime_signal::IrfftFloatGetNeededMemory,
                ::anet_runtime::anet_micro_runtime_signal::IrfftFloatInit>,
      IrfftPrepare<kAnetRuntimeFloat32>,
      IrfftEval<float, ::anet_runtime::anet_micro_runtime_signal::IrfftFloatApply>);
  return &r;
}

ANET_MICRO_RUNTIMERegistration* Register_IRFFT_INT16() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      IrfftInit<int16_t, ::anet_runtime::anet_micro_runtime_signal::IrfftInt16GetNeededMemory,
                ::anet_runtime::anet_micro_runtime_signal::IrfftInt16Init>,
      IrfftPrepare<kAnetRuntimeInt16>,
      IrfftEval<int16_t, ::anet_runtime::anet_micro_runtime_signal::IrfftInt16Apply>);
  return &r;
}

ANET_MICRO_RUNTIMERegistration* Register_IRFFT_INT32() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      IrfftInit<int32_t, ::anet_runtime::anet_micro_runtime_signal::IrfftInt32GetNeededMemory,
                ::anet_runtime::anet_micro_runtime_signal::IrfftInt32Init>,
      IrfftPrepare<kAnetRuntimeInt32>,
      IrfftEval<int32_t, ::anet_runtime::anet_micro_runtime_signal::IrfftInt32Apply>);
  return &r;
}

}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_IRFFT;
using micro::anet_micro_runtime_signal::Register_IRFFT_FLOAT;
using micro::anet_micro_runtime_signal::Register_IRFFT_INT16;
using micro::anet_micro_runtime_signal::Register_IRFFT_INT32;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime