#include "signal/src/filter_bank_spectral_subtraction.h"

#include <stdint.h>

#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;
constexpr int kNoiseEstimateTensor = 1;

// Indices into the init flexbuffer's vector.
// The parameter's name is in the comment that follows.
// Elements in the vectors are ordered alphabetically by parameter name.
// 'alternate_one_minus_smoothing'
constexpr int kAlternateOneMinusSmoothingIndex = 0;
constexpr int kAlternateSmoothingIndex = 1;       // 'alternate_smoothing'
constexpr int kClampingIndex = 2;                 // 'clamping'
constexpr int kMinSignalRemainingIndex = 3;       // 'min_signal_remaining'
constexpr int kNumChannelsIndex = 4;              // 'num_channels'
constexpr int kOneMinusSmoothingIndex = 5;        // 'one_minus_smoothing'
constexpr int kSmoothingIndex = 6;                // 'smoothing'
constexpr int kSmoothingBitsIndex = 7;            // 'smoothing_bits'
constexpr int kSpectralSubtractionBitsIndex = 8;  // 'spectral_subtraction_bits'

struct ANET_MICRO_RUNTIMESignalSpectralSubtractionParams {
  anet_micro_runtime_signal::SpectralSubtractionConfig config;
  uint32_t* noise_estimate;
  size_t noise_estimate_size;
};

void FilterBankSpectralSubtractionResetState(
    ANET_MICRO_RUNTIMESignalSpectralSubtractionParams* params) {
  memset(params->noise_estimate, 0,
         sizeof(uint32_t) * params->config.num_channels);
}

void* FilterBankSpectralSubtractionInit(AnetRuntimeContext* context,
                                        const char* buffer, size_t length) {
  auto* params = static_cast<ANET_MICRO_RUNTIMESignalSpectralSubtractionParams*>(
      context->AllocatePersistentBuffer(
          context, sizeof(ANET_MICRO_RUNTIMESignalSpectralSubtractionParams)));

  if (params == nullptr || !anet_runtime::FlexbufferHoldsVectorOf(
                               reinterpret_cast<const uint8_t*>(buffer), length,
                               kSpectralSubtractionBitsIndex + 1)) {
    return nullptr;
  }

  anet_runtime::FlexbufferWrapper fbw(reinterpret_cast<const uint8_t*>(buffer),
                                length);
  params->config.alternate_one_minus_smoothing =
      fbw.ElementAsInt32(kAlternateOneMinusSmoothingIndex);
  params->config.alternate_smoothing =
      fbw.ElementAsInt32(kAlternateSmoothingIndex);
  params->config.clamping = fbw.ElementAsBool(kClampingIndex);
  params->config.min_signal_remaining =
      fbw.ElementAsInt32(kMinSignalRemainingIndex);
  params->config.num_channels = fbw.ElementAsInt32(kNumChannelsIndex);
  params->config.one_minus_smoothing =
      fbw.ElementAsInt32(kOneMinusSmoothingIndex);
  params->config.one_minus_smoothing =
      fbw.ElementAsInt32(kOneMinusSmoothingIndex);
  params->config.smoothing = fbw.ElementAsInt32(kSmoothingIndex);
  params->config.smoothing_bits = fbw.ElementAsInt32(kSmoothingBitsIndex);
  params->config.spectral_subtraction_bits =
      fbw.ElementAsInt32(kSpectralSubtractionBitsIndex);
  if (params->config.num_channels < 0) {
    return nullptr;
  }
  params->noise_estimate =
      static_cast<uint32_t*>(context->AllocatePersistentBuffer(
          context,
          static_cast<size_t>(params->config.num_channels) * sizeof(uint32_t)));

  if (params->noise_estimate == nullptr) {
    return nullptr;
  }

  return params;
}

AnetRuntimeStatus FilterBankSpectralSubtractionPrepare(AnetRuntimeContext* context,
                                                  AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 2);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  AnetRuntimeTensor* noise_estimate =
      micro_context->AllocateTempOutputTensor(node, kNoiseEstimateTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE(context, noise_estimate != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(noise_estimate), 1);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeUInt32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeUInt32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, noise_estimate->type, kAnetRuntimeUInt32);

  auto* params =
      reinterpret_cast<ANET_MICRO_RUNTIMESignalSpectralSubtractionParams*>(node->user_data);
  ANET_RUNTIME_ENSURE(context, params != nullptr);
  const int num_channels = params->config.num_channels;
  ANET_RUNTIME_ENSURE(context, num_channels >= 0);
  ANET_RUNTIME_ENSURE(context, NumElements(input) == num_channels);
  ANET_RUNTIME_ENSURE(context, NumElements(output) == num_channels);
  ANET_RUNTIME_ENSURE(context, NumElements(noise_estimate) == num_channels);
  // The evaluation shifts a uint32_t left by smoothing_bits and a uint64_t
  // right by spectral_subtraction_bits.
  ANET_RUNTIME_ENSURE(context, params->config.smoothing_bits < 32);
  ANET_RUNTIME_ENSURE(context, params->config.spectral_subtraction_bits < 64);
  AnetRuntimeTypeSizeOf(output->type, &params->noise_estimate_size);
  params->noise_estimate_size *= ElementCount(*noise_estimate->dims);

  FilterBankSpectralSubtractionResetState(params);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(noise_estimate);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus FilterBankSpectralSubtractionEval(AnetRuntimeContext* context,
                                               AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<ANET_MICRO_RUNTIMESignalSpectralSubtractionParams*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  AnetRuntimeEvalTensor* noise_estimate =
      anet_runtime::micro::GetEvalOutput(context, node, kNoiseEstimateTensor);

  const uint32_t* input_data = anet_runtime::micro::GetTensorData<uint32_t>(input);
  uint32_t* output_data = anet_runtime::micro::GetTensorData<uint32_t>(output);
  uint32_t* noise_estimate_data =
      anet_runtime::micro::GetTensorData<uint32_t>(noise_estimate);

  FilterbankSpectralSubtraction(&params->config, input_data, output_data,
                                params->noise_estimate);

  memcpy(noise_estimate_data, params->noise_estimate,
         params->noise_estimate_size);

  return kAnetRuntimeOk;
}

void FilterBankSpectralSubtractionReset(AnetRuntimeContext* context, void* buffer) {
  FilterBankSpectralSubtractionResetState(
      static_cast<ANET_MICRO_RUNTIMESignalSpectralSubtractionParams*>(buffer));
}

}  // namespace

namespace anet_micro_runtime_signal {

ANET_MICRO_RUNTIMERegistration* Register_FILTER_BANK_SPECTRAL_SUBTRACTION() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      FilterBankSpectralSubtractionInit, FilterBankSpectralSubtractionPrepare,
      FilterBankSpectralSubtractionEval,
      /*Free*/ nullptr, FilterBankSpectralSubtractionReset);
  return &r;
}

}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_FILTER_BANK_SPECTRAL_SUBTRACTION;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
