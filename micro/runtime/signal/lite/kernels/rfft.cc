#include "signal/src/rfft.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <memory>
#include <vector>

#include "flatbuffers/flexbuffers.h"
#include "signal/lite/kernels/kernel_util.h"
#include "signal/lite/kernels/signal_ops.h"
#include "signal/src/complex.h"
#include "anet_runtime/c/c_api_opaque.h"
#include "anet_runtime/c/common.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
namespace lite {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

struct RfftParams {
  int32_t fft_length = 0;
  int32_t input_size = 0;
  int32_t input_length = 0;
  int32_t output_length = 0;
  AnetRuntimeType fft_type = kAnetRuntimeNoType;
  std::vector<int8_t> work_area;
  std::vector<int8_t> state;
};

template <typename T>
void EvalRfft(RfftParams* params, const AnetRuntimeOpaqueTensor* input,
              AnetRuntimeOpaqueTensor* output,
              void (*apply_fn)(void*, const T*, Complex<T>*)) {
  const T* input_data = GetTensorData<T>(input);
  Complex<T>* output_data = GetTensorData<Complex<T>>(output);
  T* work_area = reinterpret_cast<T*>(params->work_area.data());

  for (int input_idx = 0, output_idx = 0; input_idx < params->input_size;
       input_idx += params->input_length, output_idx += params->output_length) {
    memcpy(work_area, &input_data[input_idx], sizeof(T) * params->input_length);
    // Zero-pad input to FFT length.
    memset(&work_area[params->input_length], 0,
           sizeof(T) * (params->fft_length - params->input_length));
    apply_fn(params->state.data(), work_area, &output_data[output_idx]);
  }
}

void* Init(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
           const char* buffer, size_t length) {
  std::unique_ptr<RfftParams> params(new RfftParams);
  const flexbuffers::Map m = GetFlexbufferMap(buffer, length);
  params->fft_length = m["fft_length"].AsInt32();
  int32_t tensor_type = m["T"].AsInt32();

  switch (tensor_type) {
    case kTensorTypeFloat32: {
      params->fft_type = kAnetRuntimeFloat32;
      size_t state_size =
          ::anet_micro_runtime_signal::RfftFloatGetNeededMemory(params->fft_length);
      params->work_area.resize(sizeof(float) * params->fft_length);
      params->state.resize(state_size);
      ::anet_micro_runtime_signal::RfftFloatInit(params->fft_length, params->state.data(),
                                   state_size);
      break;
    }
    case kTensorTypeInt16: {
      params->fft_type = kAnetRuntimeInt16;
      size_t state_size =
          ::anet_micro_runtime_signal::RfftInt16GetNeededMemory(params->fft_length);
      params->work_area.resize(sizeof(int16_t) * params->fft_length);
      params->state.resize(state_size);
      ::anet_micro_runtime_signal::RfftInt16Init(params->fft_length, params->state.data(),
                                   state_size);
      break;
    }
    case kTensorTypeInt32: {
      params->fft_type = kAnetRuntimeInt32;
      size_t state_size =
          ::anet_micro_runtime_signal::RfftInt32GetNeededMemory(params->fft_length);
      params->work_area.resize(sizeof(int32_t) * params->fft_length);
      params->state.resize(state_size);
      ::anet_micro_runtime_signal::RfftInt32Init(params->fft_length, params->state.data(),
                                   state_size);
      break;
    }
    default:
      ANET_RUNTIME_OPAQUE_KERNEL_LOG(
          context, "Type %d is currently not supported by SignalRfft.",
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

  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(input),
                           AnetRuntimeOpaqueTensorNumDims(output));

  auto* params = static_cast<RfftParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  ANET_RUNTIME_OPAQUE_ENSURE(context, params != nullptr);

  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                 params->fft_type);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 params->fft_type);

  int input_dims = AnetRuntimeOpaqueTensorNumDims(input);
  int output_dims = AnetRuntimeOpaqueTensorNumDims(output);
  ANET_RUNTIME_OPAQUE_ENSURE(context, input_dims >= 1);
  params->input_length = AnetRuntimeOpaqueTensorDim(input, input_dims - 1);
  params->input_size = GetFlatSize(input);
  // Divide by 2 because output is complex pairs.
  params->output_length = AnetRuntimeOpaqueTensorDim(output, output_dims - 1) / 2;

  ANET_RUNTIME_OPAQUE_ENSURE(context, params->input_length <= params->fft_length);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  auto* params = static_cast<RfftParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);

  switch (params->fft_type) {
    case kAnetRuntimeFloat32:
      EvalRfft<float>(params, input, output, ::anet_micro_runtime_signal::RfftFloatApply);
      break;
    case kAnetRuntimeInt16:
      EvalRfft<int16_t>(params, input, output, ::anet_micro_runtime_signal::RfftInt16Apply);
      break;
    case kAnetRuntimeInt32:
      EvalRfft<int32_t>(params, input, output, ::anet_micro_runtime_signal::RfftInt32Apply);
      break;
    default:
      ANET_RUNTIME_OPAQUE_KERNEL_LOG(context, "Invalid Rfft Type %d.",
                                params->fft_type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeOperator* CreateRfftOperator() {
  static AnetRuntimeOperator* op =
      MakeOperator("SignalRfft", Init, DeleteParams<RfftParams>, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_RFFT() {
  static ::AnetRuntimeRegistration r =
      MakeRegistration("SignalRfft", CreateRfftOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
