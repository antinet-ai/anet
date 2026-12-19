#include "signal/src/filter_bank.h"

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
constexpr int kWeightTensor = 1;
constexpr int kUnweightTensor = 2;
constexpr int kChFreqStartsTensor = 3;
constexpr int kChWeightStartsTensor = 4;
constexpr int kChannelWidthsTensor = 5;
constexpr int kOutputTensor = 0;

struct FilterBankParams {
  anet_micro_runtime_signal::FilterbankConfig config{};
  std::vector<uint64_t> work_area;
};

void* Init(void* /*user_data*/, AnetRuntimeOpaqueContext* /*context*/,
           const char* buffer, size_t length) {
  auto* params = new FilterBankParams;
  const flexbuffers::Map m = GetFlexbufferMap(buffer, length);
  params->config.num_channels = m["num_channels"].AsInt32();
  params->work_area.resize(params->config.num_channels + 1);
  return params;
}

AnetRuntimeStatus Prepare(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                     AnetRuntimeOpaqueNode* node) {
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueNodeNumberOfInputs(node), 6);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueNodeNumberOfOutputs(node), 1);

  const AnetRuntimeOpaqueTensor* input0 =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, input0 != nullptr);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(input0), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input0),
                                 kAnetRuntimeUInt32);

  for (int i = 1; i < 6; ++i) {
    const AnetRuntimeOpaqueTensor* input =
        AnetRuntimeOpaqueNodeGetInput(context, node, i);
    ANET_RUNTIME_OPAQUE_ENSURE(context, input != nullptr);
    ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(input), 1);
    ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                   kAnetRuntimeInt16);
  }

  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, output != nullptr);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(output), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 kAnetRuntimeUInt64);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  auto* params =
      static_cast<FilterBankParams*>(AnetRuntimeOpaqueNodeGetUserData(node));

  const AnetRuntimeOpaqueTensor* input0 =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  const AnetRuntimeOpaqueTensor* input1 =
      AnetRuntimeOpaqueNodeGetInput(context, node, kWeightTensor);
  const AnetRuntimeOpaqueTensor* input2 =
      AnetRuntimeOpaqueNodeGetInput(context, node, kUnweightTensor);
  const AnetRuntimeOpaqueTensor* input3 =
      AnetRuntimeOpaqueNodeGetInput(context, node, kChFreqStartsTensor);
  const AnetRuntimeOpaqueTensor* input4 =
      AnetRuntimeOpaqueNodeGetInput(context, node, kChWeightStartsTensor);
  const AnetRuntimeOpaqueTensor* input5 =
      AnetRuntimeOpaqueNodeGetInput(context, node, kChannelWidthsTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);

  params->config.weights = GetTensorData<int16_t>(input1);
  params->config.unweights = GetTensorData<int16_t>(input2);
  params->config.channel_frequency_starts = GetTensorData<int16_t>(input3);
  params->config.channel_weight_starts = GetTensorData<int16_t>(input4);
  params->config.channel_widths = GetTensorData<int16_t>(input5);

  const uint32_t* input_data = GetTensorData<uint32_t>(input0);
  uint64_t* output_data = GetTensorData<uint64_t>(output);
  anet_micro_runtime_signal::FilterbankAccumulateChannels(&params->config, input_data,
                                            params->work_area.data());

  // Discard channel 0, which is scratch space.
  memcpy(output_data, params->work_area.data() + 1,
         AnetRuntimeOpaqueTensorByteSize(output));
  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeOperator* CreateFilterBankOperator() {
  static AnetRuntimeOperator* op = MakeOperator(
      "SignalFilterBank", Init, DeleteParams<FilterBankParams>, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_FILTER_BANK() {
  static ::AnetRuntimeRegistration r =
      MakeRegistration("SignalFilterBank", CreateFilterBankOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
