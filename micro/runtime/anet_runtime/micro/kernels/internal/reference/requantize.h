#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_REQUANTIZE_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_REQUANTIZE_H_

#include <algorithm>
#include <cstdint>
#include <limits>

#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/types.h"

namespace anet_runtime {
namespace micro {
namespace reference_ops {

template <typename input_type, typename output_type>
inline void Requantize(const input_type* input_data, int32_t size,
                       int32_t effective_scale_multiplier,
                       int32_t effective_scale_shift, int32_t input_zeropoint,
                       int32_t output_zeropoint, output_type* output_data) {
  const bool same_scale =
      (effective_scale_multiplier == 1 << 30 && effective_scale_shift == 1);
  if (same_scale) {
    const bool mixed_type_int8_uint8 =
        std::is_same<input_type, int8_t>::value &&
        std::is_same<output_type, uint8_t>::value;
    const bool mixed_type_uint8_int8 =
        std::is_same<input_type, uint8_t>::value &&
        std::is_same<output_type, int8_t>::value;
    const int64_t zero_point_diff = static_cast<int64_t>(input_zeropoint) - output_zeropoint;
    // Fast path to do requantization for the case when just a shift of 128 is
    // needed.
    if ((mixed_type_int8_uint8 && zero_point_diff == -128) ||
        (mixed_type_uint8_int8 && zero_point_diff == 128)) {
      for (int i = 0; i < size; ++i) {
        output_data[i] = input_data[i] ^ 0x80;
      }
      return;
    }
  }
  static constexpr int32_t kMinOutput = std::numeric_limits<output_type>::min();
  static constexpr int32_t kMaxOutput = std::numeric_limits<output_type>::max();
  // The zero points come from the model, so the difference and the sum are taken in 64 bits;
  // the difference saturates to int32 for the multiply. Every result that fitted in int32
  // before is unchanged (specs/0076).
  constexpr int64_t kInt32Min = std::numeric_limits<int32_t>::min();
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  for (int i = 0; i < size; ++i) {
    const int64_t centred_input = static_cast<int64_t>(input_data[i]) - input_zeropoint;
    const int32_t input =
        static_cast<int32_t>(std::clamp(centred_input, kInt32Min, kInt32Max));
    const int64_t output =
        static_cast<int64_t>(MultiplyByQuantizedMultiplier(
            input, effective_scale_multiplier, effective_scale_shift)) +
        output_zeropoint;
    const int64_t clamped_output = std::clamp<int64_t>(output, kMinOutput, kMaxOutput);
    output_data[i] = static_cast<output_type>(clamped_output);
  }
}

}  // namespace reference_ops
}  // namespace micro
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_REQUANTIZE_H_
