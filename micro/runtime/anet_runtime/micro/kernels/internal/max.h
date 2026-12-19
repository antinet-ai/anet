#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_MAX_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_MAX_H_

#include <cmath>

namespace anet_runtime {
namespace micro {

#if defined(ANET_RUNTIME_USE_GLOBAL_MAX) || defined(__ZEPHYR__)
inline float AnetRuntimeMax(const float& x, const float& y) {
  return std::max(x, y);
}
#else
template <class T>
inline T AnetRuntimeMax(const T& x, const T& y) {
  return std::fmax(x, y);
}
#endif

}  // namespace micro

#ifndef ANET_RUNTIME_KERNELS_INTERNAL_MAX_H_
#define ANET_RUNTIME_KERNELS_INTERNAL_MAX_H_
using micro::AnetRuntimeMax;
#endif  // ANET_RUNTIME_KERNELS_INTERNAL_MAX_H_

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_MAX_H_
