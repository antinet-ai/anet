#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_RESHAPE_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_RESHAPE_H_

#include <cstdint>

#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
#if defined(VISION_P6)

struct XtensaReshapeData {
  uint8_t* p_context;  // persistent lib context for this instance saved here
  uint32_t context_size;
};
#endif  // VISION_P6

#if defined(VISION_P6)

AnetRuntimeStatus ReshapePrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus ReshapeEvalVision(const XtensaReshapeData& data,
                               const AnetRuntimeEvalTensor* input,
                               AnetRuntimeEvalTensor* output);
#endif  // VISION_P6

}  // namespace micro

#if defined(VISION_P6)
using micro::XtensaReshapeData;
#endif  // VISION_P6

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_RESHAPE_H_
