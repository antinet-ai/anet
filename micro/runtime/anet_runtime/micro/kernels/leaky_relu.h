#ifndef ANET_RUNTIME_MICRO_KERNELS_LEAKY_RELU_H_
#define ANET_RUNTIME_MICRO_KERNELS_LEAKY_RELU_H_

#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
// Input/output tensor index.
extern const int kInputTensor;
extern const int kOutputTensor;

struct LeakyReluOpData {
  // quantization parameters
  int32_t output_multiplier_alpha;
  int32_t output_shift_alpha;
  int32_t output_multiplier_identity;
  int32_t output_shift_identity;
  int32_t input_zero_point;
  int32_t output_zero_point;
};

AnetRuntimeStatus CalculateOpDataLeakyRelu(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus LeakyReluPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

}  // namespace micro

using micro::LeakyReluOpData;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_LEAKY_RELU_H_
