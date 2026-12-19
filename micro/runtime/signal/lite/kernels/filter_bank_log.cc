#include "signal/src/filter_bank_log.h"

#include <stddef.h>
#include <stdint.h>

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

struct FilterBankLogParams {
  int32_t output_scale = 0;
  int32_t input_correction_bits = 0;
};

void* Init(void* /*user_data*/, AnetRuntimeOpaqueContext* /*context*/,
           const char* buffer, size_t length) {
  auto* params = new FilterBankLogParams;
  const flexbuffers::Map m = GetFlexbufferMap(buffer, length);
  params->output_scale = m["output_scale"].AsInt32();
  params->input_correction_bits = m["input_correction_bits"].AsInt32();
  return params;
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

  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(input), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(output), 1);

  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                 kAnetRuntimeUInt32);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 kAnetRuntimeInt16);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  auto* params =
      static_cast<FilterBankLogParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);

  const uint32_t* input_data = GetTensorData<uint32_t>(input);
  int16_t* output_data = GetTensorData<int16_t>(output);
  int num_channels = AnetRuntimeOpaqueTensorDim(input, 0);

  anet_micro_runtime_signal::FilterbankLog(input_data, num_channels, params->output_scale,
                             params->input_correction_bits, output_data);
  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeOperator* CreateFilterBankLogOperator() {
  static AnetRuntimeOperator* op =
      MakeOperator("SignalFilterBankLog", Init,
                   DeleteParams<FilterBankLogParams>, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_FILTER_BANK_LOG() {
  static ::AnetRuntimeRegistration r =
      MakeRegistration("SignalFilterBankLog", CreateFilterBankLogOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
