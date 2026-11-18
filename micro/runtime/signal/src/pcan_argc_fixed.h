#ifndef SIGNAL_MICRO_KERNELS__SRC_PCAN_AGC_FIXED_H
#define SIGNAL_MICRO_KERNELS__SRC_PCAN_AGC_FIXED_H
#include <cstdint>

#include "msb.h"
#include "anet_runtime/micro/compatibility.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {

#define kPcanSnrBits 12
#define kPcanOutputBits 6

int16_t WideDynamicFunction(const uint32_t x, const int16_t* lut);

uint32_t PcanShrink(const uint32_t x);

void ApplyPcanAutoGainControlFixed(const int16_t* gain_lut, int32_t snr_shift,
                                   const uint32_t* noise_estimate,
                                   uint32_t* filterbank_output,
                                   int num_channels);

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_MICRO_KERNELS__PCAN_AGC_FIXED_H
