#ifndef ANET_RUNTIME_MICRO_KERNELS_DEQUANTIZE_H_
#define ANET_RUNTIME_MICRO_KERNELS_DEQUANTIZE_H_

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
struct DequantizeOpData {
  anet_runtime::micro::DequantizationParams quantization_params;
  // The scaling factor from input to output (aka the 'real multiplier') can
  // be represented as a fixed point multiplier plus a left shift.
  int32_t output_multiplier;
  int output_shift;
  int32_t output_zero_point;
};

AnetRuntimeStatus DequantizePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

}  // namespace micro

using micro::DequantizeOpData;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_DEQUANTIZE_H_
