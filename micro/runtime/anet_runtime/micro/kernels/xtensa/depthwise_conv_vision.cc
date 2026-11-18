#if defined(VISION_P6)

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/depthwise_conv.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_depthwise_conv.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus DepthwiseConvPrepareVision(AnetRuntimeContext* context,
                                        AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  XtensaDepthwiseConvOpData* data =
      reinterpret_cast<XtensaDepthwiseConvOpData*>(node->user_data);
  const auto& params =
      *(reinterpret_cast<const AnetRuntimeDepthwiseConvParams*>(node->builtin_data));

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kDepthwiseConvOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kDepthwiseConvInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter =
      micro_context->AllocateTempInputTensor(node, kDepthwiseConvWeightsTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);
  AnetRuntimeTensor* bias =
      micro_context->AllocateTempInputTensor(node, kDepthwiseConvBiasTensor);
  ANET_RUNTIME_ENSURE(context, bias != nullptr);

  // Dynamically allocate per-channel quantization parameters.
  const int num_channels =
      SizeOfDimension(filter, kDepthwiseConvQuantizedDimension);
  data->per_channel_output_shift_int8 = static_cast<int8_t*>(
      context->AllocatePersistentBuffer(context, num_channels));

  for (int i = 0; i < num_channels; i++) {
    data->per_channel_output_shift_int8[i] = static_cast<int8_t>(
        -1 * data->reference_op_data.per_channel_output_shift[i]);
  }

  uint32_t context_size = 0;
  uint32_t status = xiDepthwiseConvGetMemReqd_Context(&context_size);
  if (!status && context_size) {
    void* context_data =
        context->AllocatePersistentBuffer(context, context_size);
    if (context_data == nullptr) {
      return kAnetRuntimeError;
    }
    data->p_context = (uint8_t*)context_data;
    data->context_size = context_size;
  }

  const uint32_t input_height = SizeOfDimension(input, 1);
  const uint32_t input_width = SizeOfDimension(input, 2);
  const uint32_t input_depth = SizeOfDimension(input, 3);

  const uint32_t output_height = SizeOfDimension(output, 1);
  const uint32_t output_width = SizeOfDimension(output, 2);
  const uint32_t output_depth = SizeOfDimension(output, 3);

  const uint32_t filter_height = SizeOfDimension(filter, 1);
  const uint32_t filter_width = SizeOfDimension(filter, 2);

  status = xiDepthwiseConvSetContext(
      data->p_context, data->context_size, input_depth, input_width,
      input_height, output_depth, output_width, output_height, filter_width,
      filter_height, params.stride_width, input->params.zero_point,
      filter->params.zero_point, output->params.zero_point,
      data->reference_op_data.output_multiplier,
      data->reference_op_data.output_shift,
      data->reference_op_data.output_activation_min,
      data->reference_op_data.output_activation_max,
      data->reference_op_data.padding.width,
      data->reference_op_data.padding.height);
  if (status) {
    return kAnetRuntimeError;
  }

  uint32_t coefficent_size = 0;
  status = xiDepthwiseConvGetMemReqd_Coeff(data->p_context, data->context_size,
                                           &coefficent_size);
  if (status || coefficent_size == 0) {
    return kAnetRuntimeError;
  }

  void* coeff_data =
      context->AllocatePersistentBuffer(context, coefficent_size);
  if (coeff_data == nullptr) {
    return kAnetRuntimeError;
  }
  data->reorder_coefficient_bias = reinterpret_cast<int8_t*>(coeff_data);
  data->reorder_coefficient_bias_size = coefficent_size;

  AnetRuntimeTensor filter_int8;

  if (filter->type == kAnetRuntimeInt4) {
    const size_t bytes_unpacked = filter->bytes * 2;
    filter_int8.data.data = micro_context->AllocateTempBuffer(
        bytes_unpacked, anet_runtime::MicroArenaBufferAlignment());
    filter_int8.dims = filter->dims;
    filter_int8.type = kAnetRuntimeInt8;
    anet_runtime::micro::tensor_utils::UnpackDenseInt4IntoInt8(
        GetTensorData<int8_t>(filter), GetTensorShape(filter).FlatSize(),
        GetTensorData<int8_t>(&filter_int8));

  } else {
    filter_int8 = *filter;
  }

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  uint8_t* filter_data = nullptr;
  int32_t* bias_data = nullptr;

  const CompressionTensorData* filter_comp_td =
      micro_context->GetTensorCompressionData(node,
                                              kDepthwiseConvWeightsTensor);
  if (filter_comp_td != nullptr) {
    const size_t filter_data_size =
        NumElements(&filter_int8) * AnetRuntimeTypeGetSize(kAnetRuntimeInt8);
    filter_data =
        micro_context->AllocateTempBuffer(filter_data_size, sizeof(int8_t));
    if (filter_data == nullptr) {
      return kAnetRuntimeError;
    }
    const AnetRuntimeEvalTensor* filter_eval =
        anet_runtime::micro::GetEvalInput(context, node, kDepthwiseConvWeightsTensor);
    filter_data = static_cast<uint8_t*>(micro_context->DecompressTensorToBuffer(
        *filter_eval, *filter_comp_td, filter_data));
  } else {
    filter_data = GetTensorData<uint8_t>(&filter_int8);
  }

  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kDepthwiseConvBiasTensor);
  if (bias_comp_td != nullptr) {
    const size_t bias_data_size =
        NumElements(bias) * AnetRuntimeTypeGetSize(kAnetRuntimeInt32);
    bias_data = reinterpret_cast<int32_t*>(
        micro_context->AllocateTempBuffer(bias_data_size, sizeof(int32_t)));
    if (bias_data == nullptr) {
      return kAnetRuntimeError;
    }
    const AnetRuntimeEvalTensor* bias_eval =
        anet_runtime::micro::GetEvalInput(context, node, kDepthwiseConvBiasTensor);
    bias_data = static_cast<int32_t*>(micro_context->DecompressTensorToBuffer(
        *bias_eval, *bias_comp_td, bias_data));
  } else {
    bias_data = GetTensorData<int32_t>(bias);
  }

  if (filter_data == nullptr || bias_data == nullptr) {
    return kAnetRuntimeError;
  }

#else  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  uint8_t* filter_data = GetTensorData<uint8_t>(&filter_int8);
  int32_t* bias_data = GetTensorData<int32_t>(bias);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  status = xiDepthwiseConvDoCoeffReorder(
      data->p_context, data->context_size,
      reinterpret_cast<uint8_t*>(data->reorder_coefficient_bias),
      data->reorder_coefficient_bias_size, filter_data, bias_data);
  if (status) {
    return kAnetRuntimeError;
  }
  if (filter->type == kAnetRuntimeInt4) {
    micro_context->DeallocateTempBuffer(GetTensorData<uint8_t>(&filter_int8));
  }

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  if (filter_comp_td) {
    micro_context->DeallocateTempBuffer(filter_data);
  }
  if (bias_comp_td) {
    micro_context->DeallocateTempBuffer(reinterpret_cast<uint8_t*>(bias_data));
  }

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  micro_context->DeallocateTempAnetRuntimeTensor(bias);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus DepthwiseConvEvalVision(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                     const AnetRuntimeDepthwiseConvParams& params,
                                     const XtensaDepthwiseConvOpData& data,
                                     const AnetRuntimeEvalTensor* input,
                                     const AnetRuntimeEvalTensor* filter,
                                     const AnetRuntimeEvalTensor* bias,
                                     AnetRuntimeEvalTensor* output) {
  const uint32_t input_size = NumElements(input->dims);
  const uint32_t output_size = NumElements(output->dims);
  const int num_channels = filter->dims->data[kDepthwiseConvQuantizedDimension];
  xiDepthwiseConv(
      data.p_context, data.context_size,
      const_cast<int8_t*>(anet_runtime::micro::GetTensorData<int8_t>(input)),
      input_size, anet_runtime::micro::GetTensorData<int8_t>(output), output_size,
      data.reorder_coefficient_bias, data.reorder_coefficient_bias_size,
      data.reference_op_data.per_channel_output_multiplier,
      data.per_channel_output_shift_int8, num_channels,
      data.reference_op_data.padding.width,
      data.reference_op_data.padding.height);
  return kAnetRuntimeOk;
}
}  // namespace micro
}  // namespace anet_runtime
#endif  // defined(VISION_P6)
