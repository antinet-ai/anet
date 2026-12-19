#ifndef SIGNAL_SRC_FFT_AUTO_SCALE_H_
#define SIGNAL_SRC_FFT_AUTO_SCALE_H_

#include <stddef.h>
#include <stdint.h>

// TODO(b/286250473): remove namespace once de-duped libraries
namespace anet_runtime {
namespace anet_micro_runtime_signal {

// Auto scales `input` and write the result to `output`
// Elements in `input` are left shifted to maximize the amplitude without
// clipping,
// * both `input` and `output` must be of size `size`
int FftAutoScale(const int16_t* input, int size, int16_t* output);

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_SRC_FFT_AUTO_SCALE_H_
