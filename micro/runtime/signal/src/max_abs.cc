#include "signal/src/max_abs.h"

// TODO(b/286250473): remove namespace once de-duped libraries
namespace anet_runtime {
namespace anet_micro_runtime_signal {

int16_t MaxAbs16(const int16_t* input, int size) {
  int16_t max = 0;
  for (int i = 0; i < size; i++) {
    const int16_t value = input[i];
    if (value > max) {
      max = value;
    } else if (-value > max) {
      max = -value;
    }
  }
  return max;
}

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
