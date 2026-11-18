#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "flatbuffers/flexbuffers.h"
#include "signal/lite/kernels/kernel_util.h"
#include "signal/lite/kernels/signal_ops.h"
#include "signal/src/pcan_argc_fixed.h"
#include "anet_runtime/c/c_api_opaque.h"
#include "anet_runtime/c/common.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
namespace lite {
namespace {

constexpr int kInputTensor = 0;
constexpr int kNoiseEstimateTensor = 1;
constexpr int kGainLutTensor = 2;
constexpr int kOutputTensor = 0;

struct PcanParams {
  int32_t snr_shift = 0;
};

void* Init(void* /*user_data*/, AnetRuntimeOpaqueContext* /*context*/,
           const char* buffer, size_t length) {
  auto* params = new PcanParams;
  const flexbuffers::Map m = GetFlexbufferMap(buffer, length);
  params->snr_shift = m["snr_shift"].AsInt32();
  return params;
}

AnetRuntimeStatus Prepare(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                     AnetRuntimeOpaqueNode* node) {
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueNodeNumberOfInputs(node), 3);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueNodeNumberOfOutputs(node), 1);

  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, input != nullptr);
  const AnetRuntimeOpaqueTensor* noise_estimate =
      AnetRuntimeOpaqueNodeGetInput(context, node, kNoiseEstimateTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, noise_estimate != nullptr);
  const AnetRuntimeOpaqueTensor* gain_lut =
      AnetRuntimeOpaqueNodeGetInput(context, node, kGainLutTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, gain_lut != nullptr);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, output != nullptr);

  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(input), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(noise_estimate),
                           1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(gain_lut), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(output), 1);

  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                 kAnetRuntimeUInt32);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(
      context, AnetRuntimeOpaqueTensorType(noise_estimate), kAnetRuntimeUInt32);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(gain_lut),
                                 kAnetRuntimeInt16);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 kAnetRuntimeUInt32);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  auto* params = static_cast<PcanParams*>(AnetRuntimeOpaqueNodeGetUserData(node));

  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  const AnetRuntimeOpaqueTensor* noise_estimate =
      AnetRuntimeOpaqueNodeGetInput(context, node, kNoiseEstimateTensor);
  const AnetRuntimeOpaqueTensor* gain_lut =
      AnetRuntimeOpaqueNodeGetInput(context, node, kGainLutTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);

  const uint32_t* input_data = GetTensorData<uint32_t>(input);
  const uint32_t* noise_estimate_data = GetTensorData<uint32_t>(noise_estimate);
  const int16_t* gain_lut_data = GetTensorData<int16_t>(gain_lut);
  uint32_t* output_data = GetTensorData<uint32_t>(output);

  int num_channels = AnetRuntimeOpaqueTensorDim(input, 0);
  memcpy(output_data, input_data, AnetRuntimeOpaqueTensorByteSize(output));

  anet_micro_runtime_signal::ApplyPcanAutoGainControlFixed(gain_lut_data, params->snr_shift,
                                             noise_estimate_data, output_data,
                                             num_channels);
  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeOperator* CreatePcanOperator() {
  static AnetRuntimeOperator* op =
      MakeOperator("SignalPCAN", Init, DeleteParams<PcanParams>, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_PCAN() {
  static ::AnetRuntimeRegistration r =
      MakeRegistration("SignalPCAN", CreatePcanOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
