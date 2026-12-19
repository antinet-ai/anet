#include "anet_runtime/micro/system_setup.h"

namespace anet_runtime {
namespace micro {

// To add an equivalent function for your own platform, create your own
// implementation file, and place it in a subfolder named after the target. See
// anet_runtime/micro/debug_log.cc for a similar example.
void InitializeTarget() {}

}  // namespace micro
}  // namespace anet_runtime
