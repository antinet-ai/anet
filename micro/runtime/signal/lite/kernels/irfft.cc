#include "signal/src/irfft.h"

#include <stddef.h>
#include <stdint.h>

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

struct IrfftParams {
  int32_t fft_length = 0;
  int32_t input_size = 0;
  int32_t input_length = 0;
  int32_t output_length = 0;
  AnetRuntimeType fft_type = kAnetRuntimeNoType;
  std::vector<int8_t> state;
};

template <typename T>
void EvalIrfft(IrfftParams* params, const AnetRuntimeOpaqueTensor* input,
               AnetRuntimeOpaqueTensor* output,
               void (*apply_fn)(void*, const Complex<T>*, T*)) {
  const Complex<T>* input_data = GetTensorData<Complex<T>>(input);
  T* output_data = GetTensorData<T>(output);
  for (int input_idx = 0, output_idx = 0; input_idx < params->input_size;
       input_idx += params->input_length, output_idx += params->output_length) {
    apply_fn(params->state.data(), &input_data[input_idx],
             &output_data[output_idx]);
  }
}

void* Init(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
           const char* buffer, size_t length) {
  std::unique_ptr<IrfftParams> params(new IrfftParams);
  const flexbuffers::Map m = GetFlexbufferMap(buffer, length);
  params->fft_length = m["fft_length"].AsInt32();
  int32_t tensor_type = m["T"].AsInt32();

  switch (tensor_type) {
    case kTensorTypeFloat32: {
      params->fft_type = kAnetRuntimeFloat32;
      size_t state_size =
          anet_micro_runtime_signal::IrfftFloatGetNeededMemory(params->fft_length);
      params->state.resize(state_size);
      anet_micro_runtime_signal::IrfftFloatInit(params->fft_length, params->state.data(),
                                  state_size);
      break;
    }
    case kTensorTypeInt16: {
      params->fft_type = kAnetRuntimeInt16;
      size_t state_size =
          anet_micro_runtime_signal::IrfftInt16GetNeededMemory(params->fft_length);
      params->state.resize(state_size);
      anet_micro_runtime_signal::IrfftInt16Init(params->fft_length, params->state.data(),
                                  state_size);
      break;
    }
    case kTensorTypeInt32: {
      params->fft_type = kAnetRuntimeInt32;
      size_t state_size =
          anet_micro_runtime_signal::IrfftInt32GetNeededMemory(params->fft_length);
      params->state.resize(state_size);
      anet_micro_runtime_signal::IrfftInt32Init(params->fft_length, params->state.data(),
                                  state_size);
      break;
    }
    default:
      ANET_RUNTIME_OPAQUE_KERNEL_LOG(
          context, "Type %d is currently not supported by SignalIrfft.",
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

  auto* params = static_cast<IrfftParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  ANET_RUNTIME_OPAQUE_ENSURE(context, params != nullptr);

  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                 params->fft_type);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 params->fft_type);

  int input_dims = AnetRuntimeOpaqueTensorNumDims(input);
  int output_dims = AnetRuntimeOpaqueTensorNumDims(output);
  ANET_RUNTIME_OPAQUE_ENSURE(context, input_dims >= 1);
  // Divide by 2 because input is complex pairs.
  params->input_length = AnetRuntimeOpaqueTensorDim(input, input_dims - 1) / 2;
  params->input_size = GetFlatSize(input) / 2;
  params->output_length = AnetRuntimeOpaqueTensorDim(output, output_dims - 1);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  auto* params = static_cast<IrfftParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);

  switch (params->fft_type) {
    case kAnetRuntimeFloat32:
      EvalIrfft<float>(params, input, output, anet_micro_runtime_signal::IrfftFloatApply);
      break;
    case kAnetRuntimeInt16:
      EvalIrfft<int16_t>(params, input, output, anet_micro_runtime_signal::IrfftInt16Apply);
      break;
    case kAnetRuntimeInt32:
      EvalIrfft<int32_t>(params, input, output, anet_micro_runtime_signal::IrfftInt32Apply);
      break;
    default:
      ANET_RUNTIME_OPAQUE_KERNEL_LOG(context, "Invalid Irfft Type %d.",
                                params->fft_type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeOperator* CreateIrfftOperator() {
  static AnetRuntimeOperator* op = MakeOperator(
      "SignalIrfft", Init, DeleteParams<IrfftParams>, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_IRFFT() {
  static ::AnetRuntimeRegistration r =
      MakeRegistration("SignalIrfft", CreateIrfftOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
