#ifndef ANET_RUNTIME_MICRO_PORTABLE_TYPE_TO_ANET_RUNTIMETYPE_H_
#define ANET_RUNTIME_MICRO_PORTABLE_TYPE_TO_ANET_RUNTIMETYPE_H_

// Most of the definitions have been moved to this subheader so that Micro
// can include it without relying on <string> and <complex>, which isn't
// available on all platforms.

// Arduino build defines abs as a macro here. That is invalid C++, and breaks
// libc++'s <complex> header, undefine it.
#ifdef abs
#undef abs
#endif

#include <stdint.h>

#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

// Map statically from a C++ type to a AnetRuntimeType. Used in interpreter for
// safe casts.
// Example:
//  typeToAnetRuntimeType<bool>() -> kAnetRuntimeBool
template <typename T>
constexpr AnetRuntimeType typeToAnetRuntimeType() {
  return kAnetRuntimeNoType;
}
// Map from AnetRuntimeType to the corresponding C++ type.
// Example:
//   AnetRuntimeTypeToType<kAnetRuntimeBool>::Type -> bool
template <AnetRuntimeType ANET_RUNTIME_TYPE_ENUM>
struct AnetRuntimeTypeToType {};  // Specializations below

// Template specialization for both typeToAnetRuntimeType and AnetRuntimeTypeToType.
#define MATCH_TYPE_AND_ANET_RUNTIME_TYPE(CPP_TYPE, ANET_RUNTIME_TYPE_ENUM) \
  template <>                                                  \
  constexpr AnetRuntimeType typeToAnetRuntimeType<CPP_TYPE>() {          \
    return ANET_RUNTIME_TYPE_ENUM;                                   \
  }                                                            \
  template <>                                                  \
  constexpr AnetRuntimeType typeToAnetRuntimeType<const CPP_TYPE>() {    \
    return ANET_RUNTIME_TYPE_ENUM;                                   \
  }                                                            \
  template <>                                                  \
  struct AnetRuntimeTypeToType<ANET_RUNTIME_TYPE_ENUM> {                  \
    using Type = CPP_TYPE;                                     \
  }

// No string mapping is included here, since the Antinet runtime packed representation
// doesn't correspond to a C++ type well.
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(int32_t, kAnetRuntimeInt32);
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(uint32_t, kAnetRuntimeUInt32);
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(int16_t, kAnetRuntimeInt16);
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(uint16_t, kAnetRuntimeUInt16);
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(int64_t, kAnetRuntimeInt64);
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(float, kAnetRuntimeFloat32);
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(unsigned char, kAnetRuntimeUInt8);
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(int8_t, kAnetRuntimeInt8);
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(bool, kAnetRuntimeBool);
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(AnetRuntimeFloat16, kAnetRuntimeFloat16);
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(AnetRuntimeBFloat16, kAnetRuntimeBFloat16);
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(double, kAnetRuntimeFloat64);
MATCH_TYPE_AND_ANET_RUNTIME_TYPE(uint64_t, kAnetRuntimeUInt64);

#undef MATCH_TYPE_AND_ANET_RUNTIME_TYPE

}  // namespace micro

#ifndef ANET_RUNTIME_PORTABLE_TYPE_TO_ANET_RUNTIMETYPE_H_
#define ANET_RUNTIME_PORTABLE_TYPE_TO_ANET_RUNTIMETYPE_H_
using micro::AnetRuntimeTypeToType;
using micro::typeToAnetRuntimeType;
#endif  // ANET_RUNTIME_PORTABLE_TYPE_TO_ANET_RUNTIMETYPE_H_

}  // namespace anet_runtime
#endif  // ANET_RUNTIME_MICRO_PORTABLE_TYPE_TO_ANET_RUNTIMETYPE_H_
