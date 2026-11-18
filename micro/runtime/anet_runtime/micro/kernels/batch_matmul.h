#ifndef ANET_RUNTIME_MICRO_KERNELS_BATCH_MATMUL_H_
#define ANET_RUNTIME_MICRO_KERNELS_BATCH_MATMUL_H_

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
struct QuantizationOpDataBatchMatmul {
  // The scaling factor from input to output (aka the 'real multiplier') can
  // be represented as a fixed point multiplier plus a left shift.
  int32_t output_multiplier;
  int output_shift;  // exponent

  // The range of the fused activation layer. For example for kNone and
  // int8_t these would be -128 and 127.
  int32_t output_activation_min;
  int32_t output_activation_max;

  int32_t lhs_zero_point;
  int32_t rhs_zero_point;
  int32_t output_zero_point;
};

struct OpDataBatchMatmul {
  QuantizationOpDataBatchMatmul* quantization;

  // Transpose tensors and state
  AnetRuntimeEvalTensor* lhs_transposed_tensor;
  AnetRuntimeEvalTensor* rhs_transposed_tensor;
  bool rhs_is_transposed;
  bool lhs_is_constant_tensor;
  bool rhs_is_constant_tensor;
};

extern const int kBatchMatmulInputLhsTensor;
extern const int kBatchMatmulInputRhsTensor;
extern const int kBatchMatmulOutputTensor;

AnetRuntimeStatus ReshapeOutputTensor(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                 const RuntimeShape& extended_lhs_shape,
                                 const RuntimeShape& extended_rhs_shape,
                                 bool adj_x, bool adj_y, int output_rank,
                                 AnetRuntimeTensor* output);

template <typename T>
void TransposeRowsColumnsImpl(const AnetRuntimeEvalTensor& tensor_in,
                              AnetRuntimeEvalTensor* tensor_out);

AnetRuntimeStatus TransposeRowsColumns(const AnetRuntimeEvalTensor& tensor_in,
                                  AnetRuntimeEvalTensor* tensor_out);

RuntimeShape SwapRowColumnDims(const RuntimeShape& shape);

ANET_MICRO_RUNTIMERegistration Register_BATCH_MATMUL();

#if defined(CMSIS_NN)

// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8 matrix multiplication and uses the latency optimized
// implementations.
ANET_MICRO_RUNTIMERegistration Register_BATCH_MATMUL_INT8();

// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int16 matrix multiplication and uses the latency optimized
// implementations.
ANET_MICRO_RUNTIMERegistration Register_BATCH_MATMUL_INT16();

#else
inline ANET_MICRO_RUNTIMERegistration Register_BATCH_MATMUL_INT8() {
  return Register_BATCH_MATMUL();
}

inline ANET_MICRO_RUNTIMERegistration Register_BATCH_MATMUL_INT16() {
  return Register_BATCH_MATMUL();
}
#endif  // defined(CMSIS_NN)

}  // namespace micro

using micro::OpDataBatchMatmul;
using micro::QuantizationOpDataBatchMatmul;
using micro::Register_BATCH_MATMUL;
using micro::Register_BATCH_MATMUL_INT16;
using micro::Register_BATCH_MATMUL_INT8;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_BATCH_MATMUL_H_
