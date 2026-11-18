#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_CPPMATH_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_CPPMATH_H_

#include <cmath>

namespace anet_runtime {
namespace micro {

#if defined(ANET_RUNTIME_USE_GLOBAL_CMATH_FUNCTIONS) || \
    (defined(__ANDROID__) && !defined(__NDK_MAJOR__)) || defined(__ZEPHYR__)
#define ANET_RUNTIME_GLOBAL_STD_PREFIX
#else
#define ANET_RUNTIME_GLOBAL_STD_PREFIX std
#endif

#define DECLARE_STD_GLOBAL_SWITCH1(tf_name, std_name) \
  template <class T>                                  \
  inline T tf_name(const T x) {                       \
    return ANET_RUNTIME_GLOBAL_STD_PREFIX::std_name(x);    \
  }

DECLARE_STD_GLOBAL_SWITCH1(AnetRuntimeRound, round)
DECLARE_STD_GLOBAL_SWITCH1(AnetRuntimeExpm1, expm1)

}  // namespace micro

#ifndef ANET_RUNTIME_KERNELS_INTERNAL_CPPMATH_H_
#define ANET_RUNTIME_KERNELS_INTERNAL_CPPMATH_H_
using micro::AnetRuntimeExpm1;
using micro::AnetRuntimeRound;
#endif  // ANET_RUNTIME_KERNELS_INTERNAL_CPPMATH_H_

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_CPPMATH_H_
