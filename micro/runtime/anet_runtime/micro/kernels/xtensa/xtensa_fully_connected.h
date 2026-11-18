#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_FULLY_CONNECTED_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_FULLY_CONNECTED_H_

#include <cstdint>

#include "anet_runtime/micro/kernels/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
struct XtensaFullyConnectedOpData {
  OpDataFullyConnected reference_op_data;

#if defined(VISION_P6)
  int8_t* reorder_coefficient_bias;  // buffers used to keep reordered coeff and
                                     // biases.
  uint32_t reorder_coefficient_bias_size;
  uint8_t* p_context;  // persistent lib context for this instance saved here
  uint32_t context_size;
#endif  // VISION_P6
};

#if defined(HIFIMINI)
void FullyConnectedEvalHifimini(
    const FullyConnectedParams& params, const RuntimeShape& input_shape,
    const int8_t* input_data, const RuntimeShape& filter_shape,
    const int8_t* filter_data, const RuntimeShape& bias_shape,
    const int32_t* bias_data, const RuntimeShape& output_shape,
    int8_t* output_data);
#endif  // defined(HIFIMINI)

#if defined(VISION_P6)
AnetRuntimeStatus FullyConnectedPrepareVision(AnetRuntimeContext* context,
                                         AnetRuntimeNode* node);

AnetRuntimeStatus FullyConnectedEvalVision(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                      const AnetRuntimeConvParams& params,
                                      const XtensaFullyConnectedOpData& data,
                                      const AnetRuntimeEvalTensor* input,
                                      const AnetRuntimeEvalTensor* filter,
                                      const AnetRuntimeEvalTensor* bias,
                                      AnetRuntimeEvalTensor* output);
#endif  // VISION_P6

void* XtensaInitFullyConnected(AnetRuntimeContext* context, const char* buffer,
                               size_t length);

AnetRuntimeStatus XtensaEvalFullyConnectedQuantizedInt8(
    AnetRuntimeContext* context, AnetRuntimeNode* node, const OpDataFullyConnected& data,
    const AnetRuntimeEvalTensor* input, const AnetRuntimeEvalTensor* filter,
    const AnetRuntimeEvalTensor* bias, AnetRuntimeEvalTensor* output);

AnetRuntimeStatus XtensaEvalFullyConnectedQuantizedInt16(
    AnetRuntimeContext* context, AnetRuntimeNode* node, const OpDataFullyConnected& data,
    const AnetRuntimeEvalTensor* input, const AnetRuntimeEvalTensor* filter,
    const AnetRuntimeEvalTensor* bias, AnetRuntimeEvalTensor* output);

AnetRuntimeStatus XtensaEvalFullyConnectedFloat32(
    AnetRuntimeContext* context, AnetRuntimeNode* node, const OpDataFullyConnected& data,
    const AnetRuntimeEvalTensor* input, const AnetRuntimeEvalTensor* filter,
    const AnetRuntimeEvalTensor* bias, AnetRuntimeEvalTensor* output);

AnetRuntimeStatus XtensaCalculateOpDataFullyConnected(
    AnetRuntimeContext* context, AnetRuntimeFusedActivation activation,
    AnetRuntimeType data_type, const AnetRuntimeTensor* input, const AnetRuntimeTensor* filter,
    const AnetRuntimeTensor* bias, AnetRuntimeTensor* output, OpDataFullyConnected* data);

AnetRuntimeStatus XtensaPrepareFullyConnected(AnetRuntimeContext* context,
                                         AnetRuntimeNode* node);

}  // namespace micro

using micro::XtensaFullyConnectedOpData;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_FULLY_CONNECTED_H_
