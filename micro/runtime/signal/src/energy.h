#ifndef SIGNAL_ENERGY_H_
#define SIGNAL_ENERGY_H_

#include <stdint.h>

#include "signal/src/complex.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
// TODO(b/286250473): remove namespace once de-duped libraries above

// Calculates the power spectrum from a DFT output in [start_index, end_index)
// (clamped to [0, output_size]) and zeros elements outside that range.
//
// * `input` and `output` must each have at least `output_size` elements.
void SpectrumToEnergy(const Complex<int16_t>* input, int start_index,
                      int end_index, int output_size, uint32_t* output);

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_ENERGY_H_
