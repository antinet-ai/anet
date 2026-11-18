#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_DEPTHWISE_CONV_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_DEPTHWISE_CONV_H_

#include <cstdint>

#include "anet_runtime/micro/kernels/depthwise_conv.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
struct XtensaDepthwiseConvOpData {
  OpDataConv reference_op_data;

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
  int scratch_tensor_index;
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)

#if defined(VISION_P6)
  int8_t* reorder_coefficient_bias;  // buffers used to keep reordered coeff and
                                     // biases.
  uint32_t reorder_coefficient_bias_size;
  int8_t* per_channel_output_shift_int8;
  uint8_t* p_context;  // persistent lib context for this instance saved here
  uint32_t context_size;
#endif  // VISION_P6
};

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
AnetRuntimeStatus DepthwiseConvPrepareHifi(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus DepthwiseConvEvalHifiInt8(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                       const AnetRuntimeDepthwiseConvParams& params,
                                       const XtensaDepthwiseConvOpData& data,
                                       const AnetRuntimeEvalTensor* input,
                                       const AnetRuntimeEvalTensor* filter,
                                       const AnetRuntimeEvalTensor* bias,
                                       AnetRuntimeEvalTensor* output);

AnetRuntimeStatus DepthwiseConvEvalHifiInt16(AnetRuntimeContext* context,
                                        AnetRuntimeNode* node,
                                        const AnetRuntimeDepthwiseConvParams& params,
                                        const XtensaDepthwiseConvOpData& data,
                                        const AnetRuntimeEvalTensor* input,
                                        const AnetRuntimeEvalTensor* filter,
                                        const AnetRuntimeEvalTensor* bias,
                                        AnetRuntimeEvalTensor* output);

AnetRuntimeStatus DepthwiseConvReferenceEvalInt8(AnetRuntimeContext* context,
                                            AnetRuntimeNode* node);
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)

#if defined(VISION_P6)

AnetRuntimeStatus DepthwiseConvPrepareVision(AnetRuntimeContext* context,
                                        AnetRuntimeNode* node);

AnetRuntimeStatus DepthwiseConvEvalVision(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                     const AnetRuntimeDepthwiseConvParams& params,
                                     const XtensaDepthwiseConvOpData& data,
                                     const AnetRuntimeEvalTensor* input,
                                     const AnetRuntimeEvalTensor* filter,
                                     const AnetRuntimeEvalTensor* bias,
                                     AnetRuntimeEvalTensor* output);

#endif  // VISION_P6

}  // namespace micro

using micro::XtensaDepthwiseConvOpData;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_DEPTHWISE_CONV_H_
