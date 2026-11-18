#include "signal/micro/kernels/fft_auto_scale_kernel.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "signal/src/fft_auto_scale.h"
#include "signal/src/max_abs.h"
#include "signal/src/msb.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_context.h"

#if XCHAL_HAVE_HIFI3
#include <xtensa/tie/xt_hifi3.h>
namespace {
// Implementation for DSPs that support the Hifi3 ISA. Bit exact with the
// portable version below.
int XtensaFftAutoScale(const int16_t* input, int size, int16_t* output) {
  const int16_t max = anet_runtime::anet_micro_runtime_signal::MaxAbs16(input, size);
  int scale_bits = (sizeof(int16_t) * 8) -
                   anet_runtime::anet_micro_runtime_signal::MostSignificantBit32(max) - 1;
  int i;
  if (scale_bits > 0) {
    const ae_int16x4* input_16x4_ptr =
        reinterpret_cast<const ae_int16x4*>(input);
    ae_int16x4* output_16x4_ptr = reinterpret_cast<ae_int16x4*>(output);
    const int num_iterations = ((size + 3) >> 2);
    for (i = 0; i < num_iterations; ++i) {
      ae_int16x4 input_16x4;
      AE_L16X4_IP(input_16x4, input_16x4_ptr, 8);
      ae_f16x4 input_f16x4 = *reinterpret_cast<ae_f16x4*>(&input_16x4);
      input_f16x4 = AE_SLAA16S(input_f16x4, scale_bits);
      input_16x4 = *reinterpret_cast<ae_int16x4*>(&input_f16x4);
      AE_S16X4_IP(input_16x4, output_16x4_ptr, 8);
    }
  } else {
    memcpy(output, input, size * sizeof(output[0]));
    scale_bits = 0;
  }
  return scale_bits;
}
}  // namespace
#endif

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;
constexpr int kScaleBitTensor = 1;

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  AnetRuntimeEvalTensor* scale_bit =
      anet_runtime::micro::GetEvalOutput(context, node, kScaleBitTensor);

  const int16_t* input_data = anet_runtime::micro::GetTensorData<int16_t>(input);
  int16_t* output_data = anet_runtime::micro::GetTensorData<int16_t>(output);
  int32_t* scale_bit_data = anet_runtime::micro::GetTensorData<int32_t>(scale_bit);

#if XCHAL_HAVE_HIFI3
  *scale_bit_data =
      XtensaFftAutoScale(input_data, output->dims->data[0], output_data);
#else
  *scale_bit_data =
      anet_micro_runtime_signal::FftAutoScale(input_data, output->dims->data[0], output_data);
#endif
  return kAnetRuntimeOk;
}

}  // namespace

// TODO(b/286250473): remove namespace once de-duped libraries
namespace anet_micro_runtime_signal {

ANET_MICRO_RUNTIMERegistration* Register_FFT_AUTO_SCALE() {
  static ANET_MICRO_RUNTIMERegistration r =
      anet_runtime::micro::RegisterOp(nullptr, FftAutoScalePrepare, Eval);
  return &r;
}

}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_FFT_AUTO_SCALE;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
