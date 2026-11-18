#include "signal/src/window.h"

#include <cstdint>

// TODO(b/286250473): remove namespace once de-duped libraries
namespace anet_micro_runtime_signal {

void ApplyWindow(const int16_t* input, const int16_t* window, int size,
                 int shift, int16_t* output) {
  for (int i = 0; i < size; ++i) {
    int32_t raw = (static_cast<int32_t>(input[i]) * window[i]) >> shift;
    if (raw < INT16_MIN) {
      output[i] = INT16_MIN;
    } else if (raw > INT16_MAX) {
      output[i] = INT16_MAX;
    } else {
      output[i] = static_cast<int16_t>(raw);
    }
  }
}
}  // namespace anet_micro_runtime_signal
