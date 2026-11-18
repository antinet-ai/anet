// Reference implementation of timer functions.  Platforms are not required to
// implement these timer methods, but they are required to enable profiling.

// On platforms that have a POSIX stack or C library, it can be written using
// methods from <sys/time.h> or clock() from <time.h>.

// To add an equivalent function for your own platform, create your own
// implementation file, and place it in a subfolder with named after the OS
// you're targeting. For example, see the Cortex M bare metal version in
// anet_runtime/micro/cortex_m_generic/micro_time.cc

#include "anet_runtime/micro/micro_time.h"

#if defined(ANET_RUNTIME_USE_CTIME)
#include <ctime>
#endif

namespace anet_runtime {
namespace micro {

#if !defined(ANET_RUNTIME_USE_CTIME)

// Reference implementation of the ticks_per_second() function that's required
// for a platform to support Antinet runtime for Microcontrollers profiling.
// This returns 0 by default because timing is an optional feature that builds
// without errors on platforms that do not need it.
uint32_t ticks_per_second() { return 0; }

// Reference implementation of the GetCurrentTimeTicks() function that's
// required for a platform to support Antinet runtime for Microcontrollers
// profiling. This returns 0 by default because timing is an optional feature
// that builds without errors on platforms that do not need it.
uint32_t GetCurrentTimeTicks() { return 0; }

#else  // defined(ANET_RUNTIME_USE_CTIME)

// For platforms that support ctime, we implement the micro_time interface in
// this central location.
uint32_t ticks_per_second() { return CLOCKS_PER_SEC; }

uint32_t GetCurrentTimeTicks() { return clock(); }
#endif

}  // namespace micro
}  // namespace anet_runtime
