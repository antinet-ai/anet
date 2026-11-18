#include "signal/src/filter_bank_log.h"

#include "signal/src/log.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {

void FilterbankLog(const uint32_t* input, int num_channels,
                   int32_t output_scale, uint32_t correction_bits,
                   int16_t* output) {
  for (int i = 0; i < num_channels; ++i) {
    const uint32_t scaled = input[i] << correction_bits;
    if (scaled > 1) {
      const uint32_t log_value = Log32(scaled, output_scale);
      output[i] = ((log_value < static_cast<uint32_t>(INT16_MAX))
                       ? log_value
                       : static_cast<uint32_t>(INT16_MAX));
    } else {
      output[i] = 0;
    }
  }
}

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
