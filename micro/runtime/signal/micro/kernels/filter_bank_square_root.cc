#include "signal/src/filter_bank_square_root.h"

#include <stdint.h>

#include "signal/micro/kernels/filter_bank_square_root.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kScaleBitsTensor = 1;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus FilterBankSquareRootEval(AnetRuntimeContext* context,
                                      AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* scale_bits =
      anet_runtime::micro::GetEvalInput(context, node, kScaleBitsTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  const uint64_t* input_data = anet_runtime::micro::GetTensorData<uint64_t>(input);
  const int32_t* scale_bits_data =
      anet_runtime::micro::GetTensorData<int32_t>(scale_bits);
  uint32_t* output_data = anet_runtime::micro::GetTensorData<uint32_t>(output);
  int32_t num_channels = input->dims->data[0];
  // The scale comes from another kernel's output while the model runs, so it
  // can only be checked here; FilterbankSqrt shifts a uint32_t right by it.
  ANET_RUNTIME_ENSURE(context, *scale_bits_data >= 0 && *scale_bits_data < 32);
  anet_micro_runtime_signal::FilterbankSqrt(input_data, num_channels, *scale_bits_data,
                              output_data);
  return kAnetRuntimeOk;
}

}  // namespace

namespace anet_micro_runtime_signal {

ANET_MICRO_RUNTIMERegistration* Register_FILTER_BANK_SQUARE_ROOT() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      nullptr, FilterBankSquareRootPrepare, FilterBankSquareRootEval);
  return &r;
}

}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_FILTER_BANK_SQUARE_ROOT;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
