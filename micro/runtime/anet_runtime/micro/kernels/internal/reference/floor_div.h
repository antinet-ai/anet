#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_FLOOR_DIV_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_FLOOR_DIV_H_

#include <cmath>
#include <functional>

#include "anet_runtime/micro/kernels/internal/types.h"

namespace anet_runtime {
namespace micro {
namespace reference_ops {

template <typename T>
T FloorDiv(T input1, T input2) {
  return std::floor(std::divides<double>()(static_cast<double>(input1),
                                           static_cast<double>(input2)));
}

}  // namespace reference_ops
}  // namespace micro
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_FLOOR_DIV_H_
