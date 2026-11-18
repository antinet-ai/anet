#include "anet_runtime/micro/system_setup.h"

#include <ceva-time.h>

#include "anet_runtime/micro/micro_time.h"

namespace anet_runtime {
namespace micro {

uint32_t ticks_per_second() { return 100e6; }

uint32_t GetCurrentTimeTicks() { return static_cast<uint32_t>(clock()); }

void InitializeTarget() {
  // start clock for profiler
  reset_clock();
  start_clock();
}

}  // namespace micro
}  // namespace anet_runtime
