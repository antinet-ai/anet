#include "signal/src/fft_auto_scale.h"

#include <stddef.h>
#include <stdint.h>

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
constexpr int kScaleBitTensor = 1;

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
  AnetRuntimeOpaqueTensor* scale_bit =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kScaleBitTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, scale_bit != nullptr);

  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(input), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(output), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(scale_bit), 0);

  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                 kAnetRuntimeInt16);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 kAnetRuntimeInt16);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(scale_bit),
                                 kAnetRuntimeInt32);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);
  AnetRuntimeOpaqueTensor* scale_bit =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kScaleBitTensor);

  const int16_t* input_data = GetTensorData<int16_t>(input);
  int16_t* output_data = GetTensorData<int16_t>(output);
  int32_t* scale_bit_data = GetTensorData<int32_t>(scale_bit);

  *scale_bit_data = anet_micro_runtime_signal::FftAutoScale(
      input_data, AnetRuntimeOpaqueTensorDim(output, 0), output_data);
  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeOperator* CreateFftAutoScaleOperator() {
  static AnetRuntimeOperator* op =
      MakeOperator("SignalFftAutoScale", nullptr, nullptr, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_FFT_AUTO_SCALE() {
  static ::AnetRuntimeRegistration r =
      MakeRegistration("SignalFftAutoScale", CreateFftAutoScaleOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
