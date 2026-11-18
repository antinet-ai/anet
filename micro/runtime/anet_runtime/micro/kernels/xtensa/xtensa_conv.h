#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_CONV_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_CONV_H_

#include <cstdint>

#include "anet_runtime/micro/kernels/conv.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
struct XtensaConvOpData {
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
  bool is_per_channel_quantized;
#endif  // VISION_P6
};

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
AnetRuntimeStatus ConvPrepareHifi(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus ConvEvalHifiInt8(AnetRuntimeContext* context, AnetRuntimeNode* node,
                              const AnetRuntimeConvParams& params,
                              const XtensaConvOpData& data,
                              const AnetRuntimeEvalTensor* input,
                              const AnetRuntimeEvalTensor* filter,
                              const AnetRuntimeEvalTensor* bias,
                              AnetRuntimeEvalTensor* output);

AnetRuntimeStatus ConvEvalHifiInt16(AnetRuntimeContext* context, AnetRuntimeNode* node,
                               const AnetRuntimeConvParams& params,
                               const XtensaConvOpData& data,
                               const AnetRuntimeEvalTensor* input,
                               const AnetRuntimeEvalTensor* filter,
                               const AnetRuntimeEvalTensor* bias,
                               AnetRuntimeEvalTensor* output);

#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)

#if defined(VISION_P6)

AnetRuntimeStatus ConvPrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus ConvEvalVision(AnetRuntimeContext* context, AnetRuntimeNode* node,
                            const AnetRuntimeConvParams& params,
                            const XtensaConvOpData& data,
                            const AnetRuntimeEvalTensor* input,
                            const AnetRuntimeEvalTensor* filter,
                            const AnetRuntimeEvalTensor* bias,
                            AnetRuntimeEvalTensor* output);

#endif  // VISION_P6

AnetRuntimeStatus ConvReferenceEvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus ConvReferenceEvalInt16(AnetRuntimeContext* context, AnetRuntimeNode* node);

void* ConvInitXtensa(AnetRuntimeContext* context, const char* buffer, size_t length);
AnetRuntimeStatus ConvPrepareXtensa(AnetRuntimeContext* context, AnetRuntimeNode* node);

}  // namespace micro

using micro::XtensaConvOpData;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_CONV_H_
