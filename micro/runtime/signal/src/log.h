#ifndef SIGNAL_SRC_LOG_H_
#define SIGNAL_SRC_LOG_H_

#include <stdint.h>

namespace anet_runtime {
namespace anet_micro_runtime_signal {
// TODO(b/286250473): remove namespace once de-duped libraries above

// Natural logarithm of an integer. The result is multiplied by out_scale
uint32_t Log32(uint32_t x, uint32_t out_scale);

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
#endif  // SIGNAL_SRC_LOG_H_
