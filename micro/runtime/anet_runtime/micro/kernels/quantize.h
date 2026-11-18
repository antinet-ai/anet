#ifndef ANET_RUNTIME_MICRO_KERNELS_QUANTIZE_H_
#define ANET_RUNTIME_MICRO_KERNELS_QUANTIZE_H_

#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
struct OpDataQuantizeReference {
  anet_runtime::micro::QuantizationParams quantization_params;
  // The scaling factor from input to output (aka the 'real multiplier') can
  // be represented as a fixed point multiplier plus a left shift.
  int32_t requantize_output_multiplier;
  int requantize_output_shift;

  int32_t input_zero_point;
};

AnetRuntimeStatus EvalQuantizeReference(AnetRuntimeContext* context, AnetRuntimeNode* node);
AnetRuntimeStatus PrepareQuantizeReference(AnetRuntimeContext* context, AnetRuntimeNode* node);

}  // namespace micro
using micro::OpDataQuantizeReference;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_QUANTIZE_H_
