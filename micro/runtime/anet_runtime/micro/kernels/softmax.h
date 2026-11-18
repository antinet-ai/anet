#ifndef ANET_RUNTIME_MICRO_KERNELS_SOFTMAX_H_
#define ANET_RUNTIME_MICRO_KERNELS_SOFTMAX_H_

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

inline constexpr int kSoftmaxInputTensor = 0;
inline constexpr int kSoftmaxOutputTensor = 0;

void* SoftmaxInit(AnetRuntimeContext* context, const char* buffer, size_t length);

// Common helper function to SoftmaxPrepare.
AnetRuntimeStatus CalculateSoftmaxParams(AnetRuntimeContext* context,
                                    const AnetRuntimeTensor* input,
                                    AnetRuntimeTensor* output,
                                    const AnetRuntimeSoftmaxParams* params,
                                    SoftmaxParams* op_data);

AnetRuntimeStatus SoftmaxPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

// This is the most generic ANET_MICRO_RUNTIMERegistration. The actual supported types
// may still be target dependent. The only requirement is that every
// implementation (reference or optimized) must define this function.
ANET_MICRO_RUNTIMERegistration Register_SOFTMAX();

#if defined(XTENSA) || defined(CMSIS_NN)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8 input and int16 output.
ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_INT8_INT16();
#else
inline ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_INT8_INT16() {
  return Register_SOFTMAX();
}
#endif

#if defined(CMSIS_NN) || defined(XTENSA)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8 input/output and uses the latency optimized implementations.
ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_INT8();

// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int16 input/output and uses the latency optimized implementations.
ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_INT16();

#else
inline ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_INT8() { return Register_SOFTMAX(); }

inline ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_INT16() { return Register_SOFTMAX(); }
#endif

#if defined(XTENSA)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// float32 input/output.
ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_FLOAT32();
#else
inline ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_FLOAT32() {
  return Register_SOFTMAX();
}
#endif

}  // namespace micro
using micro::kSoftmaxInputTensor;
using micro::kSoftmaxOutputTensor;
using micro::Register_SOFTMAX;
using micro::Register_SOFTMAX_FLOAT32;
using micro::Register_SOFTMAX_INT16;
using micro::Register_SOFTMAX_INT8;
using micro::Register_SOFTMAX_INT8_INT16;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_SOFTMAX_H_
