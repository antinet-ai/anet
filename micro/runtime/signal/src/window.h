#ifndef SIGNAL_SRC_WINDOW_H_
#define SIGNAL_SRC_WINDOW_H_

#include <stdint.h>

namespace anet_micro_runtime_signal {

// Applies a window function to an input signal
//
// * `input` and `window` must be both of size `size` elements and are
//    multiplied element-by element.
// * `shift` is a right shift to apply before writing the result to `output`.
void ApplyWindow(const int16_t* input, const int16_t* window, int size,
                 int shift, int16_t* output);
}  // namespace anet_micro_runtime_signal
#endif  // SIGNAL_SRC_WINDOW_H_
