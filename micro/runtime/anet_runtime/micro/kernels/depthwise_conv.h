#ifndef ANET_RUNTIME_MICRO_KERNELS_DEPTHWISE_CONV_H_
#define ANET_RUNTIME_MICRO_KERNELS_DEPTHWISE_CONV_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/conv.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
extern const int kDepthwiseConvInputTensor;
extern const int kDepthwiseConvWeightsTensor;
extern const int kDepthwiseConvBiasTensor;
extern const int kDepthwiseConvOutputTensor;
extern const int kDepthwiseConvQuantizedDimension;

// Returns a DepthwiseParams struct with all the parameters needed for a
// float computation.
DepthwiseParams DepthwiseConvParamsFloat(
    const AnetRuntimeDepthwiseConvParams& params, const OpDataConv& data);

// Returns a DepthwiseParams struct with all the parameters needed for a
// quantized computation.
DepthwiseParams DepthwiseConvParamsQuantized(
    const AnetRuntimeDepthwiseConvParams& params, const OpDataConv& data);

// The kernels read four dimensions from each tensor before their shapes are
// compared, so the ranks are checked first.
AnetRuntimeStatus EnsureDepthwiseConvRanks(AnetRuntimeContext* context,
                                           const AnetRuntimeTensor* input,
                                           const AnetRuntimeTensor* filter,
                                           const AnetRuntimeTensor* output);

AnetRuntimeStatus CalculateOpDataDepthwiseConv(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    const AnetRuntimeDepthwiseConvParams& params, int width, int height,
    int filter_width, int filter_height, int out_width, int out_height,
    const AnetRuntimeType data_type, OpDataConv* data);

AnetRuntimeStatus DepthwiseConvPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

// This is the most generic ANET_MICRO_RUNTIMERegistration. The actual supported types
// may still be target dependent. The only requirement is that every
// implementation (reference or optimized) must define this function.
ANET_MICRO_RUNTIMERegistration Register_DEPTHWISE_CONV_2D();

#if defined(CMSIS_NN)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8 activations and int8 weights and uses the latency optimized
// implementations.
ANET_MICRO_RUNTIMERegistration Register_DEPTHWISE_CONV_2D_INT8();

// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int16 activations and int8 weights and uses the latency optimized
// implementations.
ANET_MICRO_RUNTIMERegistration Register_DEPTHWISE_CONV_2D_INT16();

// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8 activations and int4 weights and uses the latency optimized
// implementations.
ANET_MICRO_RUNTIMERegistration Register_DEPTHWISE_CONV_2D_INT4();

#else
inline ANET_MICRO_RUNTIMERegistration Register_DEPTHWISE_CONV_2D_INT8() {
  return Register_DEPTHWISE_CONV_2D();
}

inline ANET_MICRO_RUNTIMERegistration Register_DEPTHWISE_CONV_2D_INT16() {
  return Register_DEPTHWISE_CONV_2D();
}

inline ANET_MICRO_RUNTIMERegistration Register_DEPTHWISE_CONV_2D_INT4() {
  return Register_DEPTHWISE_CONV_2D();
}

#endif

}  // namespace micro
using micro::CalculateOpDataDepthwiseConv;
using micro::EnsureDepthwiseConvRanks;
using micro::DepthwiseConvParamsFloat;
using micro::DepthwiseConvParamsQuantized;
using micro::DepthwiseConvPrepare;
using micro::kDepthwiseConvBiasTensor;
using micro::kDepthwiseConvInputTensor;
using micro::kDepthwiseConvOutputTensor;
using micro::kDepthwiseConvQuantizedDimension;
using micro::kDepthwiseConvWeightsTensor;
using micro::Register_DEPTHWISE_CONV_2D;
using micro::Register_DEPTHWISE_CONV_2D_INT16;
using micro::Register_DEPTHWISE_CONV_2D_INT4;
using micro::Register_DEPTHWISE_CONV_2D_INT8;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_DEPTHWISE_CONV_H_
