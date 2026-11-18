#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_PAD_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_PAD_H_

#include <cstdint>

#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"
namespace anet_runtime {
namespace micro {
struct OpDataPad {
  PadParams params;
  int32_t output_zero_point;
};

struct XtensaPadData {
  OpDataPad reference_op_data;

#if defined(VISION_P6)
  uint8_t* p_context;  // persistent lib context for this instance saved here
  uint32_t context_size;
#endif  // VISION_P6
};

#if defined(VISION_P6)

AnetRuntimeStatus PadPrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus PadEvalVision(const XtensaPadData& data,
                           const AnetRuntimeEvalTensor* input,
                           AnetRuntimeEvalTensor* output);
#endif  // VISION_P6

}  // namespace micro

using micro::OpDataPad;
using micro::XtensaPadData;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_PAD_H_
