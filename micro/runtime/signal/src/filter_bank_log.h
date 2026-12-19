#ifndef SIGNAL_SRC_FILTER_BANK_LOG_H_
#define SIGNAL_SRC_FILTER_BANK_LOG_H_

#include <stdint.h>

namespace anet_runtime {
namespace anet_micro_runtime_signal {
// TODO(b/286250473): remove namespace once de-duped libraries above

// Apply natural log to each element in array `input` of size `num_channels`
// with pre-shift and post scaling.
// The operation is roughly equivalent to:
// `output` = min(Log(`input` << `correction_bits`) * `output_scale`, INT16_MAX)
//  Where:
//    If (input << `correction_bits`) is 1 or 0, the function returns 0
void FilterbankLog(const uint32_t* input, int num_channels,
                   int32_t output_scale, uint32_t correction_bits,
                   int16_t* output);

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_SRC_FILTER_BANK_LOG_H_
