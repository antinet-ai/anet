#ifndef ANET_RUNTIME_MICRO_KERNELS_ACTIVATION_UTILS_H_
#define ANET_RUNTIME_MICRO_KERNELS_ACTIVATION_UTILS_H_

#include <algorithm>
#include <cmath>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/cppmath.h"
#include "anet_runtime/micro/kernels/internal/max.h"
#include "anet_runtime/micro/kernels/internal/min.h"

namespace anet_runtime {
namespace ops {
namespace micro {

// Returns the floating point value for a fused activation:
inline float ActivationValFloat(AnetRuntimeFusedActivation act, float a) {
  switch (act) {
    case kAnetRuntimeActNone:
      return a;
    case kAnetRuntimeActRelu:
      return anet_runtime::micro::AnetRuntimeMax(0.0f, a);
    case kAnetRuntimeActReluN1To1:
      return anet_runtime::micro::AnetRuntimeMax(-1.0f, anet_runtime::micro::AnetRuntimeMin(a, 1.0f));
    case kAnetRuntimeActRelu6:
      return anet_runtime::micro::AnetRuntimeMax(0.0f, anet_runtime::micro::AnetRuntimeMin(a, 6.0f));
    case kAnetRuntimeActTanh:
      return std::tanh(a);
    case kAnetRuntimeActSignBit:
      return std::signbit(a);
    case kAnetRuntimeActSigmoid:
      return 1.0f / (1.0f + std::exp(-a));
  }
  return 0.0f;  // To indicate an unsupported activation (i.e. when a new fused
                // activation is added to the enum and not handled here).
}

}  // namespace micro
}  // namespace ops
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_ACTIVATION_UTILS_H_
