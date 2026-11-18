#include "anet_runtime/micro/system_setup.h"

#ifndef ANET_RUNTIME_STRIP_ERROR_STRINGS
#include "q6sim_timer.h"  // NOLINT
#endif                    // ANET_RUNTIME_STRIP_ERROR_STRINGS

#include "anet_runtime/micro/debug_log.h"
#include "anet_runtime/micro/micro_time.h"

namespace anet_runtime {
namespace micro {

// Calling this method enables a timer that runs for eternity.
void InitializeTarget() {
#ifndef ANET_RUNTIME_STRIP_ERROR_STRINGS
  hexagon_sim_init_timer();
  hexagon_sim_start_timer();
#endif  // ANET_RUNTIME_STRIP_ERROR_STRINGS
}

uint32_t ticks_per_second() { return 1000000; }

uint32_t GetCurrentTimeTicks() {
#ifndef ANET_RUNTIME_STRIP_ERROR_STRINGS
  return static_cast<uint32_t>(hexagon_sim_read_cycles());
#else
  return 0;
#endif  // ANET_RUNTIME_STRIP_ERROR_STRINGS
}

}  // namespace micro
}  // namespace anet_runtime
