#include "signal/src/filter_bank_square_root.h"

#include "signal/src/square_root.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {

void FilterbankSqrt(const uint64_t* input, int num_channels,
                    int scale_down_bits, uint32_t* output) {
  for (int i = 0; i < num_channels; ++i) {
    output[i] = Sqrt64(input[i]) >> scale_down_bits;
  }
}

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
