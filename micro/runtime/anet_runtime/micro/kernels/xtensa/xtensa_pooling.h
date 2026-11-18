#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_POOLING_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_POOLING_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/pooling.h"
#include "anet_runtime/micro/micro_common.h"
namespace anet_runtime {
namespace micro {
struct XtensaOpDataPooling {
  OpDataPooling reference_op_data;

#if defined(VISION_P6)
  uint8_t* p_context;  // persistent lib context for this instance saved here
  uint32_t context_size;
#endif  // defined(VISION_P6)

#if defined(HIFI5)
  int scratch_tensor_index;
#endif  // defined(HIFI5)
};

#if defined(VISION_P6)

AnetRuntimeStatus AvgPoolingPrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus MaxPoolingPrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus PoolEvalVision(AnetRuntimeContext* context, AnetRuntimeNode* node,
                            const AnetRuntimePoolParams& params,
                            const XtensaOpDataPooling& data,
                            const AnetRuntimeEvalTensor* input,
                            AnetRuntimeEvalTensor* output);
#endif

#if defined(HIFI5)

AnetRuntimeStatus AveragePrepareHifi(AnetRuntimeContext* context, AnetRuntimeNode* node);
AnetRuntimeStatus AverageEvalQuantizedHifi(AnetRuntimeContext* context,
                                      const AnetRuntimeNode* node,
                                      const AnetRuntimePoolParams* params,
                                      const XtensaOpDataPooling* data,
                                      const AnetRuntimeEvalTensor* input,
                                      AnetRuntimeEvalTensor* output);

AnetRuntimeStatus MaxPrepareHifi(AnetRuntimeContext* context, AnetRuntimeNode* node);
AnetRuntimeStatus MaxEvalQuantizedHifi(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                  AnetRuntimePoolParams* params,
                                  const XtensaOpDataPooling* data,
                                  const AnetRuntimeEvalTensor* input,
                                  AnetRuntimeEvalTensor* output);

#endif  // defined(HIFI5)

void* XtensaPoolingInit(AnetRuntimeContext* context, const char* buffer,
                        size_t length);

}  // namespace micro

using micro::XtensaOpDataPooling;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_POOLING_H_
