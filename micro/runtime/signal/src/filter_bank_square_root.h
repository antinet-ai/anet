#ifndef SIGNAL_SRC_FILTER_BANK_SQUARE_ROOT_H_
#define SIGNAL_SRC_FILTER_BANK_SQUARE_ROOT_H_

#include <stdint.h>

namespace anet_runtime {
namespace anet_micro_runtime_signal {
// TODO(b/286250473): remove namespace once de-duped libraries above

// Apply square root to each element in `input`, then shift right by
// `scale_down_bits` before writing the result to `output`,
// `input` and `output` must both be of size `num_channels`
void FilterbankSqrt(const uint64_t* input, int num_channels,
                    int scale_down_bits, uint32_t* output);

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_SRC_FILTER_BANK_SQUARE_ROOT_H_
