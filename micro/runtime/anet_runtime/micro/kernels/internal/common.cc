#include "anet_runtime/micro/kernels/internal/common.h"

#include <algorithm>
#include <limits>

namespace anet_runtime {
namespace micro {

namespace {

// Computes (x * multiplier + 2^(total_shift - 1)) >> total_shift. Where the 64-bit product or
// sum would overflow, which is undefined, it saturates instead; everywhere else the result is the
// plain expression's. The final conversion to int32_t keeps the low 32 bits, as before.
int32_t RoundedProductShiftedRight(int64_t x, int64_t multiplier,
                                   int total_shift) {
  const int bounded_shift = std::min(std::max(total_shift, 1), 63);
  int64_t product;
  if (__builtin_mul_overflow(x, multiplier, &product)) {
    product = (x < 0) != (multiplier < 0)
                  ? std::numeric_limits<int64_t>::min()
                  : std::numeric_limits<int64_t>::max();
  }
  const int64_t round = static_cast<int64_t>(1) << (bounded_shift - 1);
  int64_t rounded;
  if (__builtin_add_overflow(product, round, &rounded)) {
    rounded = std::numeric_limits<int64_t>::max();
  }
  return static_cast<int32_t>(rounded >> bounded_shift);
}

int32_t ReducedMultiplier(int32_t quantized_multiplier) {
  return quantized_multiplier < 0x7FFF0000
             ? ((quantized_multiplier + (1 << 15)) >> 16)
             : 0x7FFF;
}

}  // namespace

// Single-rounding MultiplyByQuantizedMultiplier
#if ANET_RUNTIME_SINGLE_ROUNDING
int32_t MultiplyByQuantizedMultiplier(int32_t x, int32_t quantized_multiplier,
                                      int shift) {
  ANET_RUNTIME_DCHECK(quantized_multiplier >= 0);
  ANET_RUNTIME_DCHECK(shift >= -31 && shift <= 30);
  return RoundedProductShiftedRight(x, quantized_multiplier, 31 - shift);
}

int32_t MultiplyByQuantizedMultiplier(int64_t x, int32_t quantized_multiplier,
                                      int shift) {
  // The usual range: quantized_multiplier >= 0 with its fixed point at bit 31,
  // shift from -31 to +7, |x| < 2^47, and a result that fits in int32_t.
  ANET_RUNTIME_DCHECK(quantized_multiplier >= 0);
  ANET_RUNTIME_DCHECK(shift >= -31 && shift < 8);
  return RoundedProductShiftedRight(x, ReducedMultiplier(quantized_multiplier),
                                    15 - shift);
}
// Double-rounding MultiplyByQuantizedMultiplier
#else
int32_t MultiplyByQuantizedMultiplier(int32_t x, int32_t quantized_multiplier,
                                      int shift) {
  const int left_shift = shift > 0 ? shift : 0;
  const int right_shift = shift > 0 ? 0 : std::min(-shift, 31);
  return RoundingDivideByPOT(
      SaturatingRoundingDoublingHighMul(SaturatingShiftLeft(x, left_shift),
                                        quantized_multiplier),
      right_shift);
}

int32_t MultiplyByQuantizedMultiplier(int64_t x, int32_t quantized_multiplier,
                                      int shift) {
  // The usual range: quantized_multiplier >= 0 with its fixed point at bit 31,
  // shift from -31 to +7, |x| < 2^47, and a result that fits in int32_t.
  return RoundedProductShiftedRight(x, ReducedMultiplier(quantized_multiplier),
                                    15 - shift);
}
#endif  // ANET_RUNTIME_SINGLE_ROUNDING

}  // namespace micro
}  // namespace anet_runtime
