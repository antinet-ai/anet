#include <stddef.h>
#include <stdint.h>

#include "signal/src/pcan_argc_fixed.h"
#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_context.h"

namespace anet_runtime {
namespace micro {
namespace anet_micro_runtime_signal {
// TODO(b/286250473): remove namespace once de-duped libraries above

constexpr int kInputTensor = 0;
constexpr int kNoiseEstimateTensor = 1;
constexpr int kGainLutTensor = 2;
constexpr int kOutputTensor = 0;

// Indices into the init flexbuffer's vector.
// The parameter's name is in the comment that follows.
// Elements in the vectors are ordered alphabetically by parameter name.
constexpr int kSnrShiftIndex = 0;  // 'snr_shift'

struct AnetRuntimePcanParams {
  int snr_shift;
};

void* PcanInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  auto* params = static_cast<AnetRuntimePcanParams*>(
      context->AllocatePersistentBuffer(context, sizeof(AnetRuntimePcanParams)));
  if (params == nullptr || !anet_runtime::FlexbufferHoldsVectorOf(
                               reinterpret_cast<const uint8_t*>(buffer), length,
                               kSnrShiftIndex + 1)) {
    return nullptr;
  }

  anet_runtime::FlexbufferWrapper fbw(reinterpret_cast<const uint8_t*>(buffer),
                                length);
  params->snr_shift = fbw.ElementAsInt32(kSnrShiftIndex);
  return params;
}

AnetRuntimeStatus PcanPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 3);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* noise_estimate =
      micro_context->AllocateTempInputTensor(node, kNoiseEstimateTensor);
  ANET_RUNTIME_ENSURE(context, noise_estimate != nullptr);
  AnetRuntimeTensor* gain_lut =
      micro_context->AllocateTempInputTensor(node, kGainLutTensor);
  ANET_RUNTIME_ENSURE(context, gain_lut != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(noise_estimate), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(gain_lut), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 1);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeUInt32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, noise_estimate->type, kAnetRuntimeUInt32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, gain_lut->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeUInt32);

  const auto* params =
      static_cast<const AnetRuntimePcanParams*>(node->user_data);
  ANET_RUNTIME_ENSURE(context, params != nullptr);
  // The gain is shifted right as a uint64_t.
  ANET_RUNTIME_ENSURE(context,
                      params->snr_shift >= 0 && params->snr_shift < 64);
  ANET_RUNTIME_ENSURE(context, NumElements(output) == NumElements(input));
  ANET_RUNTIME_ENSURE(context,
                      NumElements(noise_estimate) == NumElements(input));
  // WideDynamicFunction indexes the table up to 4 * 32 - 6 + 2 for a 32-bit
  // noise estimate.
  ANET_RUNTIME_ENSURE(context, NumElements(gain_lut) >= 4 * 32 - 6 + 3);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(noise_estimate);
  micro_context->DeallocateTempAnetRuntimeTensor(gain_lut);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus PcanEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<AnetRuntimePcanParams*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  const AnetRuntimeEvalTensor* noise_estimate =
      anet_runtime::micro::GetEvalInput(context, node, kNoiseEstimateTensor);
  ANET_RUNTIME_ENSURE(context, noise_estimate != nullptr);
  const AnetRuntimeEvalTensor* gain_lut =
      anet_runtime::micro::GetEvalInput(context, node, kGainLutTensor);
  ANET_RUNTIME_ENSURE(context, gain_lut != nullptr);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  const uint32_t* input_data = anet_runtime::micro::GetTensorData<uint32_t>(input);
  const uint32_t* noise_estimate_data =
      anet_runtime::micro::GetTensorData<uint32_t>(noise_estimate);
  const int16_t* gain_lut_data =
      anet_runtime::micro::GetTensorData<int16_t>(gain_lut);
  uint32_t* output_data = anet_runtime::micro::GetTensorData<uint32_t>(output);

  int num_channels = input->dims->data[0];

  size_t output_byte_size;
  ANET_RUNTIME_ENSURE_OK(
      context, anet_runtime::AnetRuntimeEvalTensorByteLength(output, &output_byte_size));

  memcpy(output_data, input_data, output_byte_size);

  anet_runtime::anet_micro_runtime_signal::ApplyPcanAutoGainControlFixed(
      gain_lut_data, params->snr_shift, noise_estimate_data, output_data,
      num_channels);
  return kAnetRuntimeOk;
}

ANET_MICRO_RUNTIMERegistration* Register_PCAN() {
  static ANET_MICRO_RUNTIMERegistration r =
      anet_runtime::micro::RegisterOp(PcanInit, PcanPrepare, PcanEval);
  return &r;
}

}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_PCAN;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
