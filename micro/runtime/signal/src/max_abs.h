#ifndef SIGNAL_SRC_MAX_ABS_H_
#define SIGNAL_SRC_MAX_ABS_H_

#include <stdint.h>

// TODO(b/286250473): remove namespace once de-duped libraries
namespace anet_runtime {
namespace anet_micro_runtime_signal {

// Returns the maximum absolute value of the `size` elements in `input`
int16_t MaxAbs16(const int16_t* input, int size);

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_SRC_MAX_ABS_H_
