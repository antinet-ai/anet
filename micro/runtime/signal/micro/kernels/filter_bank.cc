#include "signal/src/filter_bank.h"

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
constexpr int kWeightTensor = 1;
constexpr int kUnweightTensor = 2;
constexpr int kChFreqStartsTensor = 3;
constexpr int kChWeightStartsTensor = 4;
constexpr int kChannelWidthsTensor = 5;
constexpr int kOutputTensor = 0;

// Indices into the init flexbuffer's vector.
// The parameter's name is in the comment that follows.
// Elements in the vectors are ordered alphabetically by parameter name.
constexpr int kNumChannelsIndex = 0;  // 'num_channels'

struct ANET_MICRO_RUNTIMESignalFilterBankParams {
  anet_micro_runtime_signal::FilterbankConfig config;
  uint64_t* work_area;
};

void* FilterBankInit(AnetRuntimeContext* context, const char* buffer,
                     size_t length) {
  auto* params = static_cast<ANET_MICRO_RUNTIMESignalFilterBankParams*>(
      context->AllocatePersistentBuffer(context,
                                        sizeof(ANET_MICRO_RUNTIMESignalFilterBankParams)));
  if (params == nullptr || !anet_runtime::FlexbufferHoldsVectorOf(
                               reinterpret_cast<const uint8_t*>(buffer), length,
                               kNumChannelsIndex + 1)) {
    return nullptr;
  }

  anet_runtime::FlexbufferWrapper fbw(reinterpret_cast<const uint8_t*>(buffer),
                                length);
  params->config.num_channels = fbw.ElementAsInt32(kNumChannelsIndex);
  if (params->config.num_channels < 0) {
    return nullptr;
  }

  params->work_area = static_cast<uint64_t*>(context->AllocatePersistentBuffer(
      context, (static_cast<size_t>(params->config.num_channels) + 1) *
                   sizeof(uint64_t)));

  if (params->work_area == nullptr) {
    return nullptr;
  }

  return params;
}

// Each channel reads channel_widths[i] values from the input spectrum and from
// the weights, starting at its two start indices; every such read must stay
// inside those tensors. The tables are model constants, so they are checked
// here once instead of on every evaluation.
AnetRuntimeStatus CheckFilterBankChannelTables(
    AnetRuntimeContext* context, int num_channels,
    const AnetRuntimeTensor* input, const AnetRuntimeTensor* weights,
    const AnetRuntimeTensor* frequency_starts,
    const AnetRuntimeTensor* weight_starts,
    const AnetRuntimeTensor* channel_widths) {
  ANET_RUNTIME_ENSURE(context, frequency_starts->data.raw != nullptr);
  ANET_RUNTIME_ENSURE(context, weight_starts->data.raw != nullptr);
  ANET_RUNTIME_ENSURE(context, channel_widths->data.raw != nullptr);
  const int64_t channels_with_scratch = static_cast<int64_t>(num_channels) + 1;
  ANET_RUNTIME_ENSURE(context,
                      NumElements(frequency_starts) >= channels_with_scratch);
  ANET_RUNTIME_ENSURE(context,
                      NumElements(weight_starts) >= channels_with_scratch);
  ANET_RUNTIME_ENSURE(context,
                      NumElements(channel_widths) >= channels_with_scratch);
  const int16_t* frequency_start_data =
      GetTensorData<int16_t>(frequency_starts);
  const int16_t* weight_start_data = GetTensorData<int16_t>(weight_starts);
  const int16_t* channel_width_data = GetTensorData<int16_t>(channel_widths);
  const int64_t input_size = NumElements(input);
  const int64_t weights_size = NumElements(weights);
  for (int64_t channel = 0; channel < channels_with_scratch; ++channel) {
    const int64_t frequency_start = frequency_start_data[channel];
    const int64_t weight_start = weight_start_data[channel];
    const int64_t width = channel_width_data[channel];
    ANET_RUNTIME_ENSURE(
        context, frequency_start >= 0 && weight_start >= 0 && width >= 0);
    ANET_RUNTIME_ENSURE(context, frequency_start + width <= input_size);
    ANET_RUNTIME_ENSURE(context, weight_start + width <= weights_size);
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus FilterBankPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 6);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  auto* params = reinterpret_cast<ANET_MICRO_RUNTIMESignalFilterBankParams*>(
      node->user_data);
  ANET_RUNTIME_ENSURE(context, params != nullptr);
  ANET_RUNTIME_ENSURE(context, params->config.num_channels >= 0);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 1);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeUInt32);

  AnetRuntimeTensor* weights =
      micro_context->AllocateTempInputTensor(node, kWeightTensor);
  ANET_RUNTIME_ENSURE(context, weights != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(weights), 1);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, weights->type, kAnetRuntimeInt16);

  AnetRuntimeTensor* unweights =
      micro_context->AllocateTempInputTensor(node, kUnweightTensor);
  ANET_RUNTIME_ENSURE(context, unweights != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(unweights), 1);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, unweights->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE(context, NumElements(unweights) == NumElements(weights));

  AnetRuntimeTensor* frequency_starts =
      micro_context->AllocateTempInputTensor(node, kChFreqStartsTensor);
  ANET_RUNTIME_ENSURE(context, frequency_starts != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(frequency_starts), 1);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, frequency_starts->type,
                               kAnetRuntimeInt16);

  AnetRuntimeTensor* weight_starts =
      micro_context->AllocateTempInputTensor(node, kChWeightStartsTensor);
  ANET_RUNTIME_ENSURE(context, weight_starts != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(weight_starts), 1);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, weight_starts->type, kAnetRuntimeInt16);

  AnetRuntimeTensor* channel_widths =
      micro_context->AllocateTempInputTensor(node, kChannelWidthsTensor);
  ANET_RUNTIME_ENSURE(context, channel_widths != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(channel_widths), 1);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, channel_widths->type,
                               kAnetRuntimeInt16);

  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 1);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeUInt64);
  ANET_RUNTIME_ENSURE(context,
                      NumElements(output) == params->config.num_channels);

  ANET_RUNTIME_ENSURE_STATUS(CheckFilterBankChannelTables(
      context, params->config.num_channels, input, weights, frequency_starts,
      weight_starts, channel_widths));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(weights);
  micro_context->DeallocateTempAnetRuntimeTensor(unweights);
  micro_context->DeallocateTempAnetRuntimeTensor(frequency_starts);
  micro_context->DeallocateTempAnetRuntimeTensor(weight_starts);
  micro_context->DeallocateTempAnetRuntimeTensor(channel_widths);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus FilterBankEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<ANET_MICRO_RUNTIMESignalFilterBankParams*>(node->user_data);

  const AnetRuntimeEvalTensor* input0 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kWeightTensor);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kUnweightTensor);
  const AnetRuntimeEvalTensor* input3 =
      anet_runtime::micro::GetEvalInput(context, node, kChFreqStartsTensor);
  const AnetRuntimeEvalTensor* input4 =
      anet_runtime::micro::GetEvalInput(context, node, kChWeightStartsTensor);
  const AnetRuntimeEvalTensor* input5 =
      anet_runtime::micro::GetEvalInput(context, node, kChannelWidthsTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  params->config.weights = anet_runtime::micro::GetTensorData<int16_t>(input1);
  params->config.unweights = anet_runtime::micro::GetTensorData<int16_t>(input2);
  params->config.channel_frequency_starts =
      anet_runtime::micro::GetTensorData<int16_t>(input3);
  params->config.channel_weight_starts =
      anet_runtime::micro::GetTensorData<int16_t>(input4);
  params->config.channel_widths = anet_runtime::micro::GetTensorData<int16_t>(input5);

  const uint32_t* input_data = anet_runtime::micro::GetTensorData<uint32_t>(input0);
  uint64_t* output_data = anet_runtime::micro::GetTensorData<uint64_t>(output);
  anet_micro_runtime_signal::FilterbankAccumulateChannels(&params->config, input_data,
                                            params->work_area);

  size_t output_size;
  AnetRuntimeTypeSizeOf(output->type, &output_size);
  output_size *= ElementCount(*output->dims);
  // Discard channel 0, which is just scratch
  memcpy(output_data, params->work_area + 1, output_size);
  return kAnetRuntimeOk;
}

}  // namespace

namespace anet_micro_runtime_signal {

ANET_MICRO_RUNTIMERegistration* Register_FILTER_BANK() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      FilterBankInit, FilterBankPrepare, FilterBankEval);
  return &r;
}

}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_FILTER_BANK;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
