#ifndef ANET_RUNTIME_MICRO_KERNELS_PRELU_H_
#define ANET_RUNTIME_MICRO_KERNELS_PRELU_H_

#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus CalculatePreluParams(const AnetRuntimeTensor* input,
                                  const AnetRuntimeTensor* alpha,
                                  AnetRuntimeTensor* output, PreluParams* params);

void BroadcastPrelu4DSlowFloat(const RuntimeShape& unextended_input1_shape,
                               const float* input1_data,
                               const RuntimeShape& unextended_input2_shape,
                               const float* input2_data,
                               const RuntimeShape& unextended_output_shape,
                               float* output_data);

AnetRuntimeStatus PreluPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

}  // namespace micro
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_PRELU_H_
