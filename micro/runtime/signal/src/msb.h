#ifndef SIGNAL_SRC_MSB_H_
#define SIGNAL_SRC_MSB_H_

#include <stdint.h>

namespace anet_runtime {
namespace anet_micro_runtime_signal {
// TODO(b/286250473): remove namespace once de-duped libraries above

// Index of the most significant bit
uint32_t MostSignificantBit32(uint32_t x);
uint32_t MostSignificantBit64(uint64_t x);

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_SRC_MSB_H_
