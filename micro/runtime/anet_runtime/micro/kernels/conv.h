#ifndef ANET_RUNTIME_MICRO_KERNELS_CONV_H_
#define ANET_RUNTIME_MICRO_KERNELS_CONV_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

struct OpDataConv {
  AnetRuntimePaddingValues padding;

  // Cached tensor zero point values for quantized operations.
  int32_t input_zero_point;
  int32_t filter_zero_point;
  int32_t output_zero_point;

  // The scaling factor from input to output (aka the 'real multiplier') can
  // be represented as a fixed point multiplier plus a left shift.
  int32_t output_multiplier;
  int output_shift;

  // Per channel output multiplier and shift.
  int32_t* per_channel_output_multiplier;
  int32_t* per_channel_output_shift;

  // The range of the fused activation layer. For example for kNone and
  // uint8_t these would be 0 and 255.
  int32_t output_activation_min;
  int32_t output_activation_max;

  // A buffer used to store unpacked filter values. This is used if the source
  // tensor is of n-bit precision that cannot be easily processed by kernels.
  int filter_buffer_index;

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  // scratch buffers for compressed tensors
  int weights_scratch_index;
  int bias_scratch_index;

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
};

extern const int kConvInputTensor;
extern const int kConvWeightsTensor;
extern const int kConvBiasTensor;
extern const int kConvOutputTensor;
extern const int kConvQuantizedDimension;

// Returns a ConvParams struct with all the parameters needed for a
// float computation.
ConvParams ConvParamsFloat(const AnetRuntimeConvParams& params,
                           const OpDataConv& data);

// Returns a ConvParams struct with all the parameters needed for a
// quantized computation.
ConvParams ConvParamsQuantized(const AnetRuntimeConvParams& params,
                               const OpDataConv& data);

AnetRuntimeStatus CalculateOpDataConv(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                 const AnetRuntimeConvParams& params, int width,
                                 int height, int filter_width,
                                 int filter_height, int out_width,
                                 int out_height, const AnetRuntimeType data_type,
                                 OpDataConv* data);

void* ConvInit(AnetRuntimeContext* context, const char* buffer, size_t length);

AnetRuntimeStatus ConvPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

// This is the most generic ANET_MICRO_RUNTIMERegistration. The actual supported types
// may still be target dependent. The only requirement is that every
// implementation (reference or optimized) must define this function.
ANET_MICRO_RUNTIMERegistration Register_CONV_2D();

#if defined(XTENSA)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8 activations and int8 weights and always calls the reference
// implementation.
ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT8REF();

#else
inline ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT8REF() {
  return Register_CONV_2D();
}
#endif  // defined(XTENSA)

#if defined(CMSIS_NN)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8 activations and int4 weights and uses the latency optimized
// implementations.
ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT4();
#else
inline ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT4() { return Register_CONV_2D(); }
#endif  // defined(CMSIS_NN)

#if defined(CMSIS_NN) || defined(XTENSA)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8 activations and int8 weights and uses the latency optimized
// implementations.
ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT8();

// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int16 activations and int8 weights and uses the latency optimized
// implementations.
ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT16();

#else
inline ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT8() { return Register_CONV_2D(); }

inline ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT16() { return Register_CONV_2D(); }
#endif  // defined(CMSIS_NN) || defined(XTENSA)

}  // namespace micro

using micro::CalculateOpDataConv;
using micro::ConvInit;
using micro::ConvParamsFloat;
using micro::ConvParamsQuantized;
using micro::ConvPrepare;
using micro::kConvBiasTensor;
using micro::kConvInputTensor;
using micro::kConvOutputTensor;
using micro::kConvQuantizedDimension;
using micro::kConvWeightsTensor;
using micro::OpDataConv;
using micro::Register_CONV_2D;
using micro::Register_CONV_2D_INT16;
using micro::Register_CONV_2D_INT4;
using micro::Register_CONV_2D_INT8;
using micro::Register_CONV_2D_INT8REF;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_CONV_H_
