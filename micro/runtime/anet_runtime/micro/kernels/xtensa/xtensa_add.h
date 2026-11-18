#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_ADD_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_ADD_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/add.h"
#include "anet_runtime/micro/micro_common.h"
namespace anet_runtime {
namespace micro {
struct XtensaAddOpData {
  OpDataAdd reference_op_data;
#if defined(VISION_P6)
  uint8_t* p_context;  // persistent lib context for this instance saved here
  uint32_t context_size;
#endif  // VISION_P6
};

#if defined(VISION_P6)

AnetRuntimeStatus AddPrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node);
AnetRuntimeStatus AddEvalQuantizedVision(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                    const AnetRuntimeAddParams& params,
                                    const XtensaAddOpData& data,
                                    const AnetRuntimeEvalTensor* input1,
                                    const AnetRuntimeEvalTensor* input2,
                                    AnetRuntimeEvalTensor* output);

#endif  // VISION_P6

}  // namespace micro

using micro::XtensaAddOpData;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_ADD_H_
