#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_ELU_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_ELU_H_

#include "anet_runtime/micro/kernels/internal/cppmath.h"
#include "anet_runtime/micro/kernels/internal/types.h"

namespace anet_runtime {
namespace micro {

namespace reference_ops {

inline void Elu(const RuntimeShape& input_shape, const float* input_data,
                const RuntimeShape& output_shape, float* output_data) {
  const int flat_size = MatchingFlatSize(input_shape, output_shape);
  for (int i = 0; i < flat_size; ++i) {
    const float val = input_data[i];
    output_data[i] = val < 0.0f ? AnetRuntimeExpm1(val) : val;
  }
}

}  // namespace reference_ops
}  // namespace micro
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_ELU_H_
