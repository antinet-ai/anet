#ifndef ANET_RUNTIME_MICRO_SYSTEM_SETUP_H_
#define ANET_RUNTIME_MICRO_SYSTEM_SETUP_H_

namespace anet_runtime {
namespace micro {

// This should called during initialization of ANET_MICRO_RUNTIME binaries and tests. It can
// be specialized if there is a need for custom target-specific initialization.
// For more information, see anet_runtime/micro/system_setup.cc.
void InitializeTarget();

}  // namespace micro

using micro::InitializeTarget;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_SYSTEM_SETUP_H_
