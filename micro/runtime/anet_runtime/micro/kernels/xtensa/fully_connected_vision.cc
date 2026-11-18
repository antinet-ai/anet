#if defined(VISION_P6)

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/conv.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_fully_connected.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
void NormalizeFCDims(uint32_t* dims, int rank) {
  if (rank < 4) {
    dims[3] = dims[rank - 1];
    dims[rank - 1] = 1;
  }
  dims[0] *= dims[1] * dims[2];
  dims[1] = 1;
  dims[2] = 1;
  return;
}

inline void OperandDims4D(uint32_t* dims, const AnetRuntimeTensor* opnd) {
  for (int i = NumDimensions(opnd) - 1, j = 0; i >= 0; i--, j++) {
    dims[j] = SizeOfDimension(opnd, i);
  }
  return;
}
AnetRuntimeStatus FullyConnectedPrepareVision(AnetRuntimeContext* context,
                                         AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  XtensaFullyConnectedOpData* data =
      reinterpret_cast<XtensaFullyConnectedOpData*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(
      node, kFullyConnectedOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter = micro_context->AllocateTempInputTensor(
      node, kFullyConnectedWeightsTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);
  AnetRuntimeTensor* bias =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedBiasTensor);

  uint32_t inputDims[4] = {1, 1, 1, 1};
  uint32_t outputDims[4] = {1, 1, 1, 1};
  uint32_t filterDims[4] = {1, 1, 1, 1};

  OperandDims4D(inputDims, input);
  OperandDims4D(outputDims, output);
  OperandDims4D(filterDims, filter);

  NormalizeFCDims(inputDims, NumDimensions(input));
  NormalizeFCDims(filterDims, NumDimensions(filter));
  NormalizeFCDims(outputDims, NumDimensions(output));

  uint32_t context_size = 0;
  uint32_t status = xiFullyConnectedGetMemReqd_Context(&context_size);
  if (!status && context_size) {
    void* context_data =
        context->AllocatePersistentBuffer(context, context_size);
    if (context_data == nullptr) {
      return kAnetRuntimeError;
    }
    data->p_context = reinterpret_cast<uint8_t*>(context_data);
    data->context_size = context_size;
  }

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
                                              kFullyConnectedWeightsTensor);
  if (filter_comp_td != nullptr) {
    const size_t filter_data_size =
        NumElements(&filter_int8) * AnetRuntimeTypeGetSize(kAnetRuntimeInt8);
    filter_data =
        micro_context->AllocateTempBuffer(filter_data_size, sizeof(int8_t));
    if (filter_data == nullptr) {
      return kAnetRuntimeError;
    }
    const AnetRuntimeEvalTensor* filter_eval = anet_runtime::micro::GetEvalInput(
        context, node, kFullyConnectedWeightsTensor);
    filter_data = static_cast<uint8_t*>(micro_context->DecompressTensorToBuffer(
        *filter_eval, *filter_comp_td, filter_data));
  } else {
    filter_data = GetTensorData<uint8_t>(&filter_int8);
  }

  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kFullyConnectedBiasTensor);
  if (bias_comp_td != nullptr) {
    ANET_RUNTIME_DCHECK(bias != nullptr);
    const size_t bias_data_size =
        NumElements(bias) * AnetRuntimeTypeGetSize(kAnetRuntimeInt32);
    bias_data = reinterpret_cast<int32_t*>(
        micro_context->AllocateTempBuffer(bias_data_size, sizeof(int32_t)));
    if (bias_data == nullptr) {
      return kAnetRuntimeError;
    }
    const AnetRuntimeEvalTensor* bias_eval =
        anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);
    ANET_RUNTIME_DCHECK(bias_eval != nullptr);
    bias_data = static_cast<int32_t*>(micro_context->DecompressTensorToBuffer(
        *bias_eval, *bias_comp_td, bias_data));
  } else {
    bias_data = GetTensorData<int32_t>(bias);
  }

  if (filter_data == nullptr || (bias != nullptr && bias_data == nullptr)) {
    return kAnetRuntimeError;
  }

#else  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  uint8_t* filter_data = GetTensorData<uint8_t>(&filter_int8);
  int32_t* bias_data = GetTensorData<int32_t>(bias);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  status = xiFullyConnectedSetContext(
      data->p_context, data->context_size, inputDims, outputDims, filterDims, 1,
      input->params.zero_point, filter->params.zero_point,
      output->params.zero_point, data->reference_op_data.output_multiplier,
      data->reference_op_data.output_shift,
      data->reference_op_data.output_activation_min,
      data->reference_op_data.output_activation_max, filter_data);

  if (status) {
    return kAnetRuntimeError;
  }

  uint32_t coefficient_size = 0;
  status = xiFullyConnectedGetMemReqd_Coeff(data->p_context, data->context_size,
                                            &coefficient_size);
  if (status || coefficient_size == 0) {
    return kAnetRuntimeError;
  }

  void* coefficient_data =
      context->AllocatePersistentBuffer(context, coefficient_size);
  if (coefficient_data == nullptr) {
    return kAnetRuntimeError;
  }
  data->reorder_coefficient_bias = reinterpret_cast<int8_t*>(coefficient_data);
  data->reorder_coefficient_bias_size = coefficient_size;

  status = xiFullyConnectedDoCoeffReorder(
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
  if (bias != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(bias);
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus FullyConnectedEvalVision(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                      const AnetRuntimeConvParams& params,
                                      const XtensaFullyConnectedOpData& data,
                                      const AnetRuntimeEvalTensor* input,
                                      const AnetRuntimeEvalTensor* filter,
                                      const AnetRuntimeEvalTensor* bias,
                                      AnetRuntimeEvalTensor* output) {
  const uint32_t input_size = NumElements(input->dims);
  const uint32_t output_size = NumElements(output->dims);
  const int num_channels = filter->dims->data[kConvQuantizedDimension];

  xiFullyConnected(
      data.p_context, data.context_size,
      const_cast<int8_t*>(anet_runtime::micro::GetTensorData<int8_t>(input)),
      input_size, anet_runtime::micro::GetTensorData<int8_t>(output), output_size,
      data.reorder_coefficient_bias, data.reorder_coefficient_bias_size, NULL,
      NULL, num_channels);
  return kAnetRuntimeOk;
}
}  // namespace micro
}  // namespace anet_runtime
#endif  // defined(VISION_P6)
