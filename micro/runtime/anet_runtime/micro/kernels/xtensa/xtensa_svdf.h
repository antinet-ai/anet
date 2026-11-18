#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_SVDF_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_SVDF_H_

#include <cstdint>

#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/svdf.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
#if defined(HIFIMINI)
AnetRuntimeStatus EvalIntegerSvdfHifimini(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    const AnetRuntimeEvalTensor* input_tensor,
    const AnetRuntimeEvalTensor* weights_feature_tensor,
    const AnetRuntimeEvalTensor* weights_time_tensor,
    const AnetRuntimeEvalTensor* bias_tensor, const AnetRuntimeSVDFParams* params,
    AnetRuntimeEvalTensor* activation_state_tensor, AnetRuntimeEvalTensor* output_tensor,
    OpDataSvdf data);
#endif  // HIFIMINI

}  // namespace micro
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_SVDF_H_
