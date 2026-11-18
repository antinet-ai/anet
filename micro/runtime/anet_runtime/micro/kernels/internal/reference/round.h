#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_ROUND_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_ROUND_H_

#include <cmath>

#include "anet_runtime/micro/kernels/internal/types.h"

namespace anet_runtime {
namespace micro {

namespace reference_ops {

inline float RoundToNearest(float value) {
  auto floor_val = std::floor(value);
  auto diff = value - floor_val;
  if ((diff < 0.5f) ||
      ((diff == 0.5f) && (static_cast<int>(floor_val) % 2 == 0))) {
    return floor_val;
  } else {
    return floor_val = floor_val + 1.0f;
  }
}

template <typename Scalar>
inline void Round(const RuntimeShape& input_shape, const Scalar* input_data,
                  const RuntimeShape& output_shape, Scalar* output_data) {
  const int flat_size = MatchingFlatSize(input_shape, output_shape);
  for (int i = 0; i < flat_size; ++i) {
    // Note that this implementation matches that of anetFramework tf.round
    // and corresponds to the bankers rounding method.
    // cfenv (for fesetround) is not yet supported universally on Android, so
    // using a work around.
    output_data[i] = static_cast<Scalar>(RoundToNearest(input_data[i]));
  }
}

}  // namespace reference_ops
}  // namespace micro
}  // namespace anet_runtime
#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_ROUND_H_
