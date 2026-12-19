#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_CEIL_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_CEIL_H_

#include <cmath>

#include "anet_runtime/micro/kernels/internal/types.h"

namespace anet_runtime {
namespace micro {

namespace reference_ops {

inline void Ceil(const RuntimeShape& input_shape, const float* input_data,
                 const RuntimeShape& output_shape, float* output_data) {
  const int flat_size = MatchingFlatSize(input_shape, output_shape);

  for (int i = 0; i < flat_size; ++i) {
    output_data[i] = std::ceil(input_data[i]);
  }
}

}  // namespace reference_ops
}  // namespace micro
}  // namespace anet_runtime
#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_CEIL_H_
