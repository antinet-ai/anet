#include "signal/src/window.h"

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
constexpr int kWeightsTensor = 1;
constexpr int kOutputTensor = 0;

struct WindowParams {
  int32_t shift = 0;
  int32_t input_size = 0;
};

void* Init(void* /*user_data*/, AnetRuntimeOpaqueContext* /*context*/,
           const char* buffer, size_t length) {
  auto* params = new WindowParams;
  const flexbuffers::Map m = GetFlexbufferMap(buffer, length);
  params->shift = m["shift"].AsInt32();
  return params;
}

AnetRuntimeStatus Prepare(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                     AnetRuntimeOpaqueNode* node) {
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueNodeNumberOfInputs(node), 2);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueNodeNumberOfOutputs(node), 1);

  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, input != nullptr);
  const AnetRuntimeOpaqueTensor* weights =
      AnetRuntimeOpaqueNodeGetInput(context, node, kWeightsTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, weights != nullptr);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, output != nullptr);

  ANET_RUNTIME_OPAQUE_ENSURE(context, AnetRuntimeOpaqueTensorNumDims(input) >= 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(weights), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(input),
                           AnetRuntimeOpaqueTensorNumDims(output));

  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                 kAnetRuntimeInt16);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(weights),
                                 kAnetRuntimeInt16);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 kAnetRuntimeInt16);

  auto* params = static_cast<WindowParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  ANET_RUNTIME_OPAQUE_ENSURE(context, params != nullptr);
  params->input_size = GetFlatSize(input);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  auto* params = static_cast<WindowParams*>(AnetRuntimeOpaqueNodeGetUserData(node));
  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  const AnetRuntimeOpaqueTensor* weights =
      AnetRuntimeOpaqueNodeGetInput(context, node, kWeightsTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);

  const int16_t* input_data = GetTensorData<int16_t>(input);
  const int16_t* weight_data = GetTensorData<int16_t>(weights);
  int16_t* output_data = GetTensorData<int16_t>(output);
  int weight_size = AnetRuntimeOpaqueTensorDim(weights, 0);

  for (int i = 0; i < params->input_size; i += weight_size) {
    ::anet_micro_runtime_signal::ApplyWindow(&input_data[i], weight_data, weight_size,
                               params->shift, &output_data[i]);
  }
  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeOperator* CreateWindowOperator() {
  static AnetRuntimeOperator* op = MakeOperator(
      "SignalWindow", Init, DeleteParams<WindowParams>, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_WINDOW() {
  static ::AnetRuntimeRegistration r =
      MakeRegistration("SignalWindow", CreateWindowOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
