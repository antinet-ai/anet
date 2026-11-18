#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_EXP_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_EXP_H_

#include <cmath>

#include "anet_runtime/micro/kernels/internal/types.h"

namespace anet_runtime {
namespace micro {
namespace reference_ops {

template <typename T>
inline void Exp(const T* input_data, const size_t num_elements,
                T* output_data) {
  for (size_t idx = 0; idx < num_elements; ++idx) {
    output_data[idx] = std::exp(input_data[idx]);
  }
}

}  // namespace reference_ops
}  // namespace micro
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_EXP_H_
