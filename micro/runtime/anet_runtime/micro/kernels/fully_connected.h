#ifndef ANET_RUNTIME_MICRO_KERNELS_FULLY_CONNECTED_H_
#define ANET_RUNTIME_MICRO_KERNELS_FULLY_CONNECTED_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
struct OpDataFullyConnected {
  // The scaling factor from input to output (aka the 'real multiplier') can
  // be represented as a fixed point multiplier plus a left shift.
  int32_t output_multiplier;
  int output_shift;
  // The range of the fused activation layer. For example for kNone and
  // uint8_t these would be 0 and 255.
  int32_t output_activation_min;
  int32_t output_activation_max;
  // The index of the temporary tensor where the quantized inputs are cached.
  int input_quantized_index;
  // Cached zero point values of tensors.
  int32_t input_zero_point;
  int32_t filter_zero_point;
  int32_t output_zero_point;

// TODO(b/258710417): enable by default once optimized fully-connected works for
// all targets.
#if !defined(HEXAGON)
  // A buffer used to store unpacked filter values. This is used if the source
  // tensor is of n-bit precision that cannot be easily processed by kernels.
  int filter_buffer_index;

  int32_t* per_channel_output_multiplier;
  int32_t* per_channel_output_shift;
  bool is_per_channel;
#endif

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  // scratch buffers for compressed tensors
  int weights_scratch_index;
  int bias_scratch_index;

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
};

extern const int kFullyConnectedInputTensor;
extern const int kFullyConnectedWeightsTensor;
extern const int kFullyConnectedBiasTensor;
extern const int kFullyConnectedOutputTensor;

// Returns a FullyConnectedParams struct with all the parameters needed for a
// float computation.
FullyConnectedParams FullyConnectedParamsFloat(
    AnetRuntimeFusedActivation activation);

// Returns a FullyConnectedParams struct with all the parameters needed for a
// quantized computation.
FullyConnectedParams FullyConnectedParamsQuantized(
    const OpDataFullyConnected& op_data);

AnetRuntimeStatus CalculateOpDataFullyConnected(
    AnetRuntimeContext* context, AnetRuntimeFusedActivation activation,
    AnetRuntimeType data_type, const AnetRuntimeTensor* input, const AnetRuntimeTensor* filter,
    const AnetRuntimeTensor* bias, AnetRuntimeTensor* output, OpDataFullyConnected* data);

// Returns an error unless the tensors have the shapes fully connected
// evaluation indexes by: a filter of [output_depth, accum_depth], an input of
// batches * accum_depth elements, an output of [..., output_depth] with
// batches rows, a bias of output_depth elements of the type evaluation reads
// for the input type, and per-channel scales along the output depth.
AnetRuntimeStatus CheckFullyConnectedShapes(AnetRuntimeContext* context,
                                            const AnetRuntimeTensor* input,
                                            const AnetRuntimeTensor* filter,
                                            const AnetRuntimeTensor* bias,
                                            const AnetRuntimeTensor* output);

// This is the most generic ANET_MICRO_RUNTIMERegistration. The actual supported types
// may still be target dependent. The only requirement is that every
// implementation (reference or optimized) must define this function.
ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED();

#if defined(CMSIS_NN) || defined(HEXAGON) || defined(XTENSA)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8.
ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_INT8();

#else
// Note that while this block gets used for both reference and optimized kernels
// that do not have any specialized implementations, the only goal here is to
// define fallback implementation that allow reference kernels to still be used
// from applications that call a more specific kernel variant.

inline ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_INT8() {
  return Register_FULLY_CONNECTED();
}

#endif

#if defined(CMSIS_NN) || defined(XTENSA)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int16.
ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_INT16();

#else
// Note that while this block gets used for both reference and optimized kernels
// that do not have any specialized implementations, the only goal here is to
// define fallback implementation that allow reference kernels to still be used
// from applications that call a more specific kernel variant.

inline ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_INT16() {
  return Register_FULLY_CONNECTED();
}

#endif

#if defined(CMSIS_NN)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8 and int4 packed kernels.
ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_INT4();

#else
// Note that while this block gets used for both reference and optimized kernels
// that do not have any specialized implementations, the only goal here is to
// define fallback implementation that allow reference kernels to still be used
// from applications that call a more specific kernel variant.

inline ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_INT4() {
  return Register_FULLY_CONNECTED();
}

#endif

#if defined(XTENSA)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// float32.
ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_FLOAT32();

#else
inline ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_FLOAT32() {
  return Register_FULLY_CONNECTED();
}

#endif

}  // namespace micro
extern const int kFullyConnectedInputTensor;
extern const int kFullyConnectedWeightsTensor;
extern const int kFullyConnectedBiasTensor;
extern const int kFullyConnectedOutputTensor;

using micro::OpDataFullyConnected;
using micro::Register_FULLY_CONNECTED;
using micro::Register_FULLY_CONNECTED_FLOAT32;
using micro::Register_FULLY_CONNECTED_INT16;
using micro::Register_FULLY_CONNECTED_INT4;
using micro::Register_FULLY_CONNECTED_INT8;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_FULLY_CONNECTED_H_
