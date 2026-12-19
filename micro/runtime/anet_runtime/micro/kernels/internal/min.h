#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_MIN_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_MIN_H_

#include <cmath>

namespace anet_runtime {
namespace micro {

#if defined(ANET_RUNTIME_USE_GLOBAL_MIN) || defined(__ZEPHYR__)
inline float AnetRuntimeMin(const float& x, const float& y) {
  return std::min(x, y);
}
#else
template <class T>
inline T AnetRuntimeMin(const T& x, const T& y) {
  return std::fmin(x, y);
}
#endif

}  // namespace micro

#ifndef ANET_RUNTIME_KERNELS_INTERNAL_MIN_H_
#define ANET_RUNTIME_KERNELS_INTERNAL_MIN_H_
using micro::AnetRuntimeMin;
#endif  // ANET_RUNTIME_KERNELS_INTERNAL_MIN_H_

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_MIN_H_
