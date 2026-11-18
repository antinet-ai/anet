#include "anet_runtime/micro/system_setup.h"

#include <arc/arc_timer.h>

namespace anet_runtime {
namespace micro {

// Only the timer need to be reset for the custom arc platform
void InitializeTarget() { _timer_default_reset(); }

}  // namespace micro
}  // namespace anet_runtime
