#include "signal/micro/kernels/fft_auto_scale_kernel.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "signal/src/fft_auto_scale.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_context.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;
constexpr int kScaleBitTensor = 1;

AnetRuntimeStatus FftAutoScaleEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  AnetRuntimeEvalTensor* scale_bit =
      anet_runtime::micro::GetEvalOutput(context, node, kScaleBitTensor);

  const int16_t* input_data = anet_runtime::micro::GetTensorData<int16_t>(input);
  int16_t* output_data = anet_runtime::micro::GetTensorData<int16_t>(output);
  int32_t* scale_bit_data = anet_runtime::micro::GetTensorData<int32_t>(scale_bit);

  *scale_bit_data =
      anet_micro_runtime_signal::FftAutoScale(input_data, output->dims->data[0], output_data);
  return kAnetRuntimeOk;
}

}  // namespace

// TODO(b/286250473): remove namespace once de-duped libraries
namespace anet_micro_runtime_signal {

ANET_MICRO_RUNTIMERegistration* Register_FFT_AUTO_SCALE() {
  static ANET_MICRO_RUNTIMERegistration r =
      anet_runtime::micro::RegisterOp(nullptr, FftAutoScalePrepare, FftAutoScaleEval);
  return &r;
}

}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_FFT_AUTO_SCALE;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
