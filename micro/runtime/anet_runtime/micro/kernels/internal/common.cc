#include "anet_runtime/micro/kernels/internal/common.h"

namespace anet_runtime {
namespace micro {

// Note on ANET_RUNTIME_NO_SANITIZE_INTEGER_OVERFLOW below:
//
// These MultiplyByQuantizedMultiplier overloads do not intentionally wrap, so
// they deliberately do NOT use WrappingMul/WrappingAdd. Under their documented
// input contract (asserted below) the arithmetic does not overflow; the
// attribute only silences UBSan reports at the contract's boundaries. Using
// wrapping here would be wrong -- it would mask a contract violation (a real
// bug) instead of letting it surface.

// Single-rounding MultiplyByQuantizedMultiplier
#if ANET_RUNTIME_SINGLE_ROUNDING
ANET_RUNTIME_NO_SANITIZE_INTEGER_OVERFLOW
int32_t MultiplyByQuantizedMultiplier(int32_t x, int32_t quantized_multiplier,
                                      int shift) {
  ANET_RUNTIME_DCHECK(quantized_multiplier >= 0);
  ANET_RUNTIME_DCHECK(shift >= -31 && shift <= 30);

  const int64_t total_shift = 31 - shift;
  const int64_t round = static_cast<int64_t>(1) << (total_shift - 1);
  int64_t result = x * static_cast<int64_t>(quantized_multiplier) + round;
  result = result >> total_shift;

  ANET_RUNTIME_DCHECK(result >= std::numeric_limits<int32_t>::min() &&
                result <= std::numeric_limits<int32_t>::max());
  return static_cast<int32_t>(result);
}

ANET_RUNTIME_NO_SANITIZE_INTEGER_OVERFLOW
int32_t MultiplyByQuantizedMultiplier(int64_t x, int32_t quantized_multiplier,
                                      int shift) {
  // Inputs:
  // - quantized_multiplier has fixed point at bit 31
  // - shift is -31 to +7 (negative for right shift)
  //
  // Assumptions: The following input ranges are assumed
  // - quantize_scale>=0  (the usual range is (1<<30) to (1>>31)-1)
  // - scaling is chosen so final scaled result fits in int32_t
  // - input x is in the range -(1<<47) <= x < (1<<47)
  ANET_RUNTIME_DCHECK(quantized_multiplier >= 0);
  ANET_RUNTIME_DCHECK(shift >= -31 && shift < 8);
  ANET_RUNTIME_DCHECK(x >= -(static_cast<int64_t>(1) << 47) &&
                x < (static_cast<int64_t>(1) << 47));

  const int32_t reduced_multiplier =
      (quantized_multiplier < 0x7FFF0000)
          ? ((quantized_multiplier + (1 << 15)) >> 16)
          : 0x7FFF;
  const int64_t total_shift = 15 - shift;
  const int64_t round = static_cast<int64_t>(1) << (total_shift - 1);
  int64_t result = x * static_cast<int64_t>(reduced_multiplier) + round;
  result = result >> total_shift;

  ANET_RUNTIME_DCHECK(result >= std::numeric_limits<int32_t>::min() &&
                result <= std::numeric_limits<int32_t>::max());
  return static_cast<int32_t>(result);
}
// Double-rounding MultiplyByQuantizedMultiplier
#else
ANET_RUNTIME_NO_SANITIZE_INTEGER_OVERFLOW
int32_t MultiplyByQuantizedMultiplier(int32_t x, int32_t quantized_multiplier,
                                      int shift) {
  int left_shift = shift > 0 ? shift : 0;
  int right_shift = shift > 0 ? 0 : -shift;
  return RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(
                                 x * (1 << left_shift), quantized_multiplier),
                             right_shift);
}

ANET_RUNTIME_NO_SANITIZE_INTEGER_OVERFLOW
int32_t MultiplyByQuantizedMultiplier(int64_t x, int32_t quantized_multiplier,
                                      int shift) {
  // Inputs:
  // - quantized_multiplier has fixed point at bit 31
  // - shift is -31 to +7 (negative for right shift)
  //
  // Assumptions: The following input ranges are assumed
  // - quantize_scale>=0  (the usual range is (1<<30) to (1>>31)-1)
  // - scaling is chosen so final scaled result fits in int32_t
  // - input x is in the range -(1<<47) <= x < (1<<47)
  assert(quantized_multiplier >= 0);
  assert(shift >= -31 && shift < 8);
  assert(x >= -(static_cast<int64_t>(1) << 47) &&
         x < (static_cast<int64_t>(1) << 47));

  int32_t reduced_multiplier = (quantized_multiplier < 0x7FFF0000)
                                   ? ((quantized_multiplier + (1 << 15)) >> 16)
                                   : 0x7FFF;
  int total_shift = 15 - shift;
  x = (x * (int64_t)reduced_multiplier) + ((int64_t)1 << (total_shift - 1));
  int32_t result = x >> total_shift;
  return result;
}
#endif  // ANET_RUNTIME_SINGLE_ROUNDING

}  // namespace micro
}  // namespace anet_runtime
