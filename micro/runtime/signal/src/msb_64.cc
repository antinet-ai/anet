#include "signal/src/msb.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
// TODO(b/286250473): remove namespace once de-duped libraries above

uint32_t MostSignificantBit64(uint64_t x) {
#if defined(__GNUC__)
  if (x) {
    return 64 - __builtin_clzll(x);
  }
  return 64;
#else
  uint32_t temp = 0;
  while (x) {
    x = x >> 1;
    ++temp;
  }
  return temp;
#endif
}

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
