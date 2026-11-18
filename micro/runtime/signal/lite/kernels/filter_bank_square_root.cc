#include "signal/src/filter_bank_square_root.h"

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
constexpr int kScaleBitsTensor = 1;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus Prepare(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                     AnetRuntimeOpaqueNode* node) {
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueNodeNumberOfInputs(node), 2);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueNodeNumberOfOutputs(node), 1);

  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, input != nullptr);
  const AnetRuntimeOpaqueTensor* scale_bits =
      AnetRuntimeOpaqueNodeGetInput(context, node, kScaleBitsTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, scale_bits != nullptr);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);
  ANET_RUNTIME_OPAQUE_ENSURE(context, output != nullptr);

  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(input), 1);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(scale_bits), 0);
  ANET_RUNTIME_OPAQUE_ENSURE_EQ(context, AnetRuntimeOpaqueTensorNumDims(output), 1);

  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(input),
                                 kAnetRuntimeUInt64);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(scale_bits),
                                 kAnetRuntimeInt32);
  ANET_RUNTIME_OPAQUE_ENSURE_TYPES_EQ(context, AnetRuntimeOpaqueTensorType(output),
                                 kAnetRuntimeUInt32);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(void* /*user_data*/, AnetRuntimeOpaqueContext* context,
                  AnetRuntimeOpaqueNode* node) {
  const AnetRuntimeOpaqueTensor* input =
      AnetRuntimeOpaqueNodeGetInput(context, node, kInputTensor);
  const AnetRuntimeOpaqueTensor* scale_bits =
      AnetRuntimeOpaqueNodeGetInput(context, node, kScaleBitsTensor);
  AnetRuntimeOpaqueTensor* output =
      AnetRuntimeOpaqueNodeGetOutput(context, node, kOutputTensor);

  const uint64_t* input_data = GetTensorData<uint64_t>(input);
  const int32_t* scale_bits_data = GetTensorData<int32_t>(scale_bits);
  uint32_t* output_data = GetTensorData<uint32_t>(output);
  int32_t num_channels = AnetRuntimeOpaqueTensorDim(input, 0);

  anet_micro_runtime_signal::FilterbankSqrt(input_data, num_channels, *scale_bits_data,
                              output_data);
  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeOperator* CreateFilterBankSquareRootOperator() {
  static AnetRuntimeOperator* op = MakeOperator("SignalFilterBankSquareRoot",
                                           nullptr, nullptr, Prepare, Eval);
  return op;
}

::AnetRuntimeRegistration* Register_FILTER_BANK_SQUARE_ROOT() {
  static ::AnetRuntimeRegistration r = MakeRegistration(
      "SignalFilterBankSquareRoot", CreateFilterBankSquareRootOperator());
  return &r;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
