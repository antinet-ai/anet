#include "signal/src/msb.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
// TODO(b/286250473): remove namespace once de-duped libraries above

// TODO(b/291167350):  can allow __builtin_clz to be used in more cases here
uint32_t MostSignificantBit32(uint32_t x) {
#if defined(__GNUC__)
  if (x) {
    return 32 - __builtin_clz(x);
  }
  return 32;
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
