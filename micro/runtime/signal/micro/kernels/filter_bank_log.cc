#include "signal/src/filter_bank_log.h"

#include <stdint.h>

#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

// Indices into the init flexbuffer's vector.
// The parameter's name is in the comment that follows.
// Elements in the vectors are ordered alphabetically by parameter name.
constexpr int kInputCorrectionBitsIndex = 0;  // 'input_correction_bits'
constexpr int kOutputScaleIndex = 1;          // 'output_scale'

struct ANET_MICRO_RUNTIMESignalLogParams {
  int input_correction_bits;
  int output_scale;
};

void* FilterBankLogInit(AnetRuntimeContext* context, const char* buffer,
                        size_t length) {
  auto* params = static_cast<ANET_MICRO_RUNTIMESignalLogParams*>(
      context->AllocatePersistentBuffer(context, sizeof(ANET_MICRO_RUNTIMESignalLogParams)));

  if (params == nullptr) {
    return nullptr;
  }
  if (!anet_runtime::FlexbufferHoldsVectorOf(
          reinterpret_cast<const uint8_t*>(buffer), length,
          kOutputScaleIndex + 1)) {
    return nullptr;
  }
  anet_runtime::FlexbufferWrapper fbw(reinterpret_cast<const uint8_t*>(buffer),
                                length);

  params->input_correction_bits = fbw.ElementAsInt32(kInputCorrectionBitsIndex);
  params->output_scale = fbw.ElementAsInt32(kOutputScaleIndex);
  return params;
}

AnetRuntimeStatus FilterBankLogPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 1);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeUInt32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE(context, NumElements(input) == NumElements(output));

  const auto* params =
      static_cast<const ANET_MICRO_RUNTIMESignalLogParams*>(node->user_data);
  ANET_RUNTIME_ENSURE(context, params != nullptr);
  // FilterbankLog shifts each uint32_t input left by the correction bits.
  ANET_RUNTIME_ENSURE(context, params->input_correction_bits >= 0 &&
                                   params->input_correction_bits < 32);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus FilterBankLogEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<ANET_MICRO_RUNTIMESignalLogParams*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  const uint32_t* input_data = anet_runtime::micro::GetTensorData<uint32_t>(input);
  int16_t* output_data = anet_runtime::micro::GetTensorData<int16_t>(output);
  int num_channels = input->dims->data[0];
  anet_micro_runtime_signal::FilterbankLog(input_data, num_channels, params->output_scale,
                             params->input_correction_bits, output_data);
  return kAnetRuntimeOk;
}

}  // namespace

namespace anet_micro_runtime_signal {

ANET_MICRO_RUNTIMERegistration* Register_FILTER_BANK_LOG() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      FilterBankLogInit, FilterBankLogPrepare, FilterBankLogEval);
  return &r;
}

}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_FILTER_BANK_LOG;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
