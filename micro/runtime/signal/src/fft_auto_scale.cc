#include "signal/src/fft_auto_scale.h"

#include <stddef.h>
#include <stdint.h>

#include "signal/src/max_abs.h"
#include "signal/src/msb.h"

// TODO(b/286250473): remove namespace once de-duped libraries
namespace anet_runtime {
namespace anet_micro_runtime_signal {

int FftAutoScale(const int16_t* input, int size, int16_t* output) {
  const int16_t max = MaxAbs16(input, size);
  int scale_bits = (sizeof(int16_t) * 8) - MostSignificantBit32(max) - 1;
  if (scale_bits <= 0) {
    scale_bits = 0;
  }
  for (int i = 0; i < size; i++) {
    // (input[i] << scale_bits) is undefined if input[i] is negative.
    // Multiply explicitly to make the code portable.
    output[i] = input[i] * (1 << scale_bits);
  }
  return scale_bits;
}
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
