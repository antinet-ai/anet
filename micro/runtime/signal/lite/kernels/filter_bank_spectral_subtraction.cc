#include "signal/src/filter_bank_spectral_subtraction.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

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
constexpr int kNoiseEstimateTensor = 1;

struct FilterBankSpectralSubtractionParams {
  anet_micro_runtime_signal::SpectralSubtractionConfig config{};
  std::vector<uint32_t> noise_estimate;
};

void* Init(void* /*user_data*/, AnetRuntimeOpaqueContext* /*context*/,
           const char* buffer, size_t length) {
  auto* params = new FilterBankSpectralSubtractionParams;
  const flexbuffers::Map m = GetFlexbufferMap(buffer, length);
  params->config.smoothing = m["smoothing"].AsInt32();
  params->config.one_minus_smoothing = m["one_minus_smoothing"].AsInt32();
  params->config.alternate_smoothing = m["alternate_smoothing"].AsInt32();
  params->config.alternate_one_minus_smoothing =
      m["alternate_one_minus_smoothing"].AsInt32();
  params->config.smoothing_bits = m["smoothing_bits"].AsInt32();
  params->config.min_signal_remaining = m["min_signal_remaining"].AsInt32();
  params->config.clamping = m["clamping"].AsBool();
  params->config.num_channels = m["num_channels"].AsInt32();
  params->config.spectral_subtraction_bits =
      m["spectral_subtraction_bits"].AsInt32();

  params->noise_estimate.assign(params->config.num_channels, 0);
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
  AnetRuntimeOpaqueTensor* noise_estimate =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kNoiseEstimateTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, noise_estimate != nullptr);

  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(input), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(output), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(noise_estimate),
                           1);

  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                 kAnetRuntimeUInt32);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 kAnetRuntimeUInt32);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(
      context, AnetRuntimeOpaqueTensorType(noise_estimate), kAnetRuntimeUInt32);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  auto* params = static_cast<FilterBankSpectralSubtractionParams*>(
      AnetRuntimeOpaqueNodeGetUserData(node));

  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);
  AnetRuntimeOpaqueTensor* noise_estimate =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kNoiseEstimateTensor);

  const uint32_t* input_data = GetTensorData<uint32_t>(input);
  uint32_t* output_data = GetTensorData<uint32_t>(output);
  uint32_t* noise_estimate_data = GetTensorData<uint32_t>(noise_estimate);

  anet_micro_runtime_signal::FilterbankSpectralSubtraction(
      &params->config, input_data, output_data, params->noise_estimate.data());

  memcpy(noise_estimate_data, params->noise_estimate.data(),
         AnetRuntimeOpaqueTensorByteSize(noise_estimate));
  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeOperator* CreateFilterBankSpectralSubtractionOperator() {
  static AnetRuntimeOperator* op = MakeOperator(
      "SignalFilterBankSpectralSubtraction", Init,
      DeleteParams<FilterBankSpectralSubtractionParams>, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_FILTER_BANK_SPECTRAL_SUBTRACTION() {
  static ::AnetRuntimeRegistration r =
      MakeRegistration("SignalFilterBankSpectralSubtraction",
                       CreateFilterBankSpectralSubtractionOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
