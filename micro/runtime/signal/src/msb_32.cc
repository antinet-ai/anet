#include "signal/src/msb.h"

#if defined(XTENSA)
#include <xtensa/tie/xt_misc.h>
#elif defined(HEXAGON)
#include <hexagon_protos.h>
#endif

namespace anet_runtime {
namespace anet_micro_runtime_signal {
// TODO(b/286250473): remove namespace once de-duped libraries above

// TODO(b/291167350):  can allow __builtin_clz to be used in more cases here
uint32_t MostSignificantBit32(uint32_t x) {
#if defined(XTENSA) && defined(XT_NSAU)
  // XT_NSAU returns the number of left shifts needed to put the MSB in the
  // leftmost position. Returns 32 if the argument is 0.
  return 32 - XT_NSAU(x);
#elif defined(HEXAGON)
  return (32 - Q6_R_cl0_R(x));
#elif defined(__GNUC__)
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
