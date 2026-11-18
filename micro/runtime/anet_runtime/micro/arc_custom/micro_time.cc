// ARC Platform micro timer implementation.

// Use default timer of arc_timer API delivered with MetaWare toolkit.

#include "anet_runtime/micro/micro_time.h"

#include <arc/arc_timer.h>

#include <limits>

namespace anet_runtime {
namespace micro {

uint32_t ticks_per_second() {
  const unsigned long clocs_per_sec_real = _timer_clocks_per_sec();
  if (clocs_per_sec_real <
      static_cast<unsigned long>(std::numeric_limits<uint32_t>::max()))
    return static_cast<uint32_t>(clocs_per_sec_real);
  else
    return std::numeric_limits<uint32_t>::max();
}

uint32_t GetCurrentTimeTicks() {
  uint32_t ticks_real = _timer_default_read();
  return ticks_real;
}

}  // namespace micro
}  // namespace anet_runtime
