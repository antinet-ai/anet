#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_FILL_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_FILL_H_

#include <cmath>

#include "anet_runtime/micro/kernels/internal/types.h"

namespace anet_runtime {
namespace micro {
namespace reference_ops {

template <typename T>
void Fill(const RuntimeShape& value_shape, const T* value_data,
          const RuntimeShape& output_shape, T* output_data) {
  ANET_RUNTIME_DCHECK_EQ(value_shape.DimensionsCount(), 0);
  const int flat_size = output_shape.FlatSize();
  for (int i = 0; i < flat_size; ++i) {
    output_data[i] = *value_data;
  }
}

}  // namespace reference_ops
}  // namespace micro
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_FILL_H_
