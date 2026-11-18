#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_FLOOR_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_FLOOR_H_

#include <cmath>

#include "anet_runtime/micro/kernels/internal/types.h"

namespace anet_runtime {
namespace micro {

namespace reference_ops {

template <typename T>
inline void Floor(const RuntimeShape& input_shape, const T* input_data,
                  const RuntimeShape& output_shape, T* output_data) {
  const int flat_size = MatchingFlatSize(input_shape, output_shape);

  for (int i = 0; i < flat_size; i++) {
    int offset = i;
    output_data[offset] =
        static_cast<T>(std::floor(static_cast<float>(input_data[offset])));
  }
}

}  // namespace reference_ops
}  // namespace micro
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_FLOOR_H_
