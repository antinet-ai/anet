#include <stddef.h>
#include <stdint.h>

#include "signal/src/complex.h"
#include "signal/src/irfft.h"
#include "signal/src/kiss_fft_wrappers/kiss_fft_int16.h"

// TODO(b/286250473): remove namespace once de-duped libraries
namespace anet_runtime {
namespace anet_micro_runtime_signal {

size_t IrfftInt16GetNeededMemory(int32_t fft_length) {
  size_t state_size = 0;
  kiss_fft_fixed16::kiss_fftr_alloc(fft_length, 1, nullptr, &state_size);
  return state_size;
}

void* IrfftInt16Init(int32_t fft_length, void* state, size_t state_size) {
  return kiss_fft_fixed16::kiss_fftr_alloc(fft_length, 1, state, &state_size);
}

void IrfftInt16Apply(void* state, const Complex<int16_t>* input,
                     int16_t* output) {
  kiss_fft_fixed16::kiss_fftri(
      static_cast<kiss_fft_fixed16::kiss_fftr_cfg>(state),
      reinterpret_cast<const kiss_fft_fixed16::kiss_fft_cpx*>(input),
      reinterpret_cast<kiss_fft_scalar*>(output));
}

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
