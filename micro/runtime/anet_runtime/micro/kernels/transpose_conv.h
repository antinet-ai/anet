#ifndef ANET_RUNTIME_MICRO_KERNELS_TRANSPOSE_CONV_H_
#define ANET_RUNTIME_MICRO_KERNELS_TRANSPOSE_CONV_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
// For the AnetRuntime transpose_conv implementation, input tensor 0 corresponds to
// the OutputShapeTensor. However, since ANET_MICRO_RUNTIME does not support dynamic tensors,
// the ANET_MICRO_RUNTIME implementation ignores input tensor 0 and the only inputs we care
// about are kFilterTensor, kInputTensor and kBiasTensor.
constexpr int kTransposeConvFilterTensor = 1;
constexpr int kTransposeConvInputTensor = 2;
constexpr int kTransposeConvBiasTensor = 3;
constexpr int kTransposeConvOutputTensor = 0;

// Conv is quantized along dimension 0:
// removed-link
constexpr int kTransposeConvQuantizedDimension = 0;

// This is the most generic ANET_MICRO_RUNTIMERegistration. The actual supported types
// may still be target dependent. The only requirement is that every
// implementation (reference or optimized) must define this function.
ANET_MICRO_RUNTIMERegistration Register_TRANSPOSE_CONV();

#if defined(CMSIS_NN)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8.
ANET_MICRO_RUNTIMERegistration Register_TRANSPOSE_CONV_INT8();

#else
// Note that while this block gets used for both reference and optimized kernels
// that do not have any specialized implementations, the only goal here is to
// define fallback implementation that allow reference kernels to still be used
// from applications that call a more specific kernel variant.

inline ANET_MICRO_RUNTIMERegistration Register_TRANSPOSE_CONV_INT8() {
  return Register_TRANSPOSE_CONV();
}

#endif

}  // namespace micro

using micro::kTransposeConvBiasTensor;
using micro::kTransposeConvFilterTensor;
using micro::kTransposeConvInputTensor;
using micro::kTransposeConvOutputTensor;
using micro::kTransposeConvQuantizedDimension;
using micro::Register_TRANSPOSE_CONV;
using micro::Register_TRANSPOSE_CONV_INT8;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_TRANSPOSE_CONV_H_
