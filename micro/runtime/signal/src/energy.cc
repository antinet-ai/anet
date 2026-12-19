#include "signal/src/energy.h"

#include <stddef.h>
#include <string.h>

#include "signal/src/complex.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
void SpectrumToEnergy(const Complex<int16_t>* input, int start_index,
                      int end_index, int output_size, uint32_t* output) {
  if (output_size <= 0) {
    return;
  }
  const int start =
      start_index < 0 ? 0
                      : (start_index > output_size ? output_size : start_index);
  const int end = end_index < start
                      ? start
                      : (end_index > output_size ? output_size : end_index);
  if (start > 0) {
    memset(output, 0, static_cast<size_t>(start) * sizeof(uint32_t));
  }
  for (int i = start; i < end; i++) {
    const int32_t real = input[i].real;
    const int32_t imag = input[i].imag;
    output[i] =
        static_cast<uint32_t>(real * real) + static_cast<uint32_t>(imag * imag);
  }
  if (end < output_size) {
    memset(output + end, 0,
           static_cast<size_t>(output_size - end) * sizeof(uint32_t));
  }
}

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
