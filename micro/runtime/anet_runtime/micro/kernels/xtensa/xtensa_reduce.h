#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_REDUCE_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_REDUCE_H_

#include <cstdint>

#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/reduce.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
struct XtensaReduceOpData {
  OpDataReduce reference_op_data;

#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  int scratch_tensor_index;
  int32_t updated_multiplier;
  int32_t updated_shift;
  int resolved_axis[4];
  int num_resolved_axis;
  bool is_hifi_supported;
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)

#if defined(VISION_P6)
  uint8_t* p_context;  // persistent lib context for this instance saved here
  uint32_t context_size;
#endif  // VISION_P6
};

#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)

AnetRuntimeStatus ReducePrepareMeanHifi(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus ReducePrepareMaxHifi(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus ReduceEvalMeanHifi(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                const XtensaReduceOpData& data);

AnetRuntimeStatus ReduceEvalMaxHifi(AnetRuntimeContext* context, AnetRuntimeNode* node,
                               const XtensaReduceOpData& data);

#elif defined(VISION_P6)

AnetRuntimeStatus ReducePrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus ReduceEvalVision(const XtensaReduceOpData& data,
                              const AnetRuntimeEvalTensor* input,
                              AnetRuntimeEvalTensor* output);

#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)

}  // namespace micro

using micro::XtensaReduceOpData;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_REDUCE_H_
