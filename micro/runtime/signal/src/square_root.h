#ifndef SIGNAL_SRC_SQUARE_ROOT_H_
#define SIGNAL_SRC_SQUARE_ROOT_H_

#include <stdint.h>

namespace anet_runtime {
namespace anet_micro_runtime_signal {
// TODO(b/286250473): remove namespace once de-duped libraries above

// Square root
uint16_t Sqrt32(uint32_t num);
uint32_t Sqrt64(uint64_t num);

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_SRC_SQUARE_ROOT_H_
