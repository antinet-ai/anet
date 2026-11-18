#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_SOFTMAX_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_SOFTMAX_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/softmax.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"

namespace anet_runtime {
namespace micro {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
inline constexpr int kInt8SoftmaxLutSize = 256;
inline constexpr int kInt8SoftmaxLutThreshold = 256;
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)

struct XtensaSoftmaxOpData {
  SoftmaxParams params;
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  int scratch_tensor_index;
  int32_t* softmax_lut;
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)
#if defined(VISION_P6)
  uint8_t* p_context;  // persistent lib context for this instance saved here
  uint32_t context_size;
#endif  // defined(VISION_P6)
};

void* XtensaInitSoftmax(AnetRuntimeContext* context, const char* buffer,
                        size_t length);

AnetRuntimeStatus XtensaPrepareSoftmax(AnetRuntimeContext* context, AnetRuntimeNode* node);

template <AnetRuntimeType kInputType, AnetRuntimeType kOutputType>
AnetRuntimeStatus XtensaPrepareSoftmaxTyped(AnetRuntimeContext* context,
                                       AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kSoftmaxInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kSoftmaxOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kInputType);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kOutputType);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return XtensaPrepareSoftmax(context, node);
}

AnetRuntimeStatus XtensaEvalSoftmaxInt8Int16(AnetRuntimeContext* context,
                                        AnetRuntimeNode* node);

#if defined(VISION_P6)
AnetRuntimeStatus SoftmaxPrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node);
AnetRuntimeStatus SoftmaxEvalVision(AnetRuntimeContext* context, AnetRuntimeNode* node,
                               const XtensaSoftmaxOpData& data,
                               const AnetRuntimeEvalTensor* input,
                               AnetRuntimeEvalTensor* output);
#endif  // defined(VISION_P6)

}  // namespace micro

using micro::XtensaSoftmaxOpData;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_SOFTMAX_H_
