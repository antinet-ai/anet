#include "signal/src/msb.h"
#include "signal/src/square_root.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {

uint16_t Sqrt32(uint32_t num) {
  if (num == 0) {
    return 0;
  };
  uint32_t res = 0;
  int max_bit_number = 32 - MostSignificantBit32(num);
  max_bit_number |= 1;
  uint32_t bit = 1u << (31 - max_bit_number);
  int iterations = (31 - max_bit_number) / 2 + 1;
  while (iterations--) {
    if (num >= res + bit) {
      num -= res + bit;
      res = (res >> 1U) + bit;
    } else {
      res >>= 1U;
    }
    bit >>= 2U;
  }
  // Do rounding - if we have the bits.
  if (num > res && res != 0xFFFF) ++res;
  return res;
}

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
