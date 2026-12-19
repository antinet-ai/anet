#include "anet_runtime/micro/kernels/fully_connected.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/reference/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/fully_connected.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

void* FullyConnectedInit(AnetRuntimeContext* context, const char* buffer,
                         size_t length) {
  return context->AllocatePersistentBuffer(context,
                                           sizeof(OpDataFullyConnected));
}

AnetRuntimeStatus FullyConnectedPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  auto* data = static_cast<OpDataFullyConnected*>(node->user_data);
  const auto params =
      static_cast<const AnetRuntimeFullyConnectedParams*>(node->builtin_data);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter = micro_context->AllocateTempInputTensor(
      node, kFullyConnectedWeightsTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);
  AnetRuntimeTensor* bias =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedBiasTensor);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(
      node, kFullyConnectedOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckFullyConnectedShapes(context, input, filter, bias, output));

  if ((input->type == kAnetRuntimeFloat32 && filter->type != kAnetRuntimeFloat32) ||
      (input->type == kAnetRuntimeInt8 &&
       (filter->type != kAnetRuntimeInt8 && filter->type != kAnetRuntimeInt4)) ||
      (input->type == kAnetRuntimeInt16 && filter->type != kAnetRuntimeInt8)) {
    MicroPrintf("Input type: %s with filter type: %s not supported.",
                AnetRuntimeTypeGetName(input->type),
                AnetRuntimeTypeGetName(filter->type));
    return kAnetRuntimeError;
  }

  if (filter->type == kAnetRuntimeInt4) {
    int filter_size =
        RuntimeShape(filter->dims->size,
                     reinterpret_cast<const int32_t*>(filter->dims->data))
            .FlatSize();
    ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, filter_size, &data->filter_buffer_index));
  }

  ANET_RUNTIME_ENSURE_OK(context, CalculateOpDataFullyConnected(
                                 context, params->activation, input->type,
                                 input, filter, bias, output, data));
  // Evaluation accumulates int16 input in 64 bits unless the bias is int32,
  // and rescales with the 64-bit MultiplyByQuantizedMultiplier.
  if (input->type == kAnetRuntimeInt16 &&
      !(bias != nullptr && bias->type == kAnetRuntimeInt32)) {
    if (data->is_per_channel) {
      for (int channel = 0;
           channel < SizeOfDimension(output, NumDimensions(output) - 1);
           ++channel) {
        ANET_RUNTIME_ENSURE(context,
                            data->per_channel_output_shift[channel] <=
                                kMaxInt64MultiplyByQuantizedMultiplierShift);
      }
    } else {
      ANET_RUNTIME_ENSURE(
          context,
          data->output_shift <= kMaxInt64MultiplyByQuantizedMultiplierShift);
    }
  }

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  // Compression scratch buffers.
  // These will only be allocated if the tensor is compressed.
  if (micro_context->IsTensorCompressed(node, kFullyConnectedWeightsTensor) &&
      filter->type == kAnetRuntimeInt4) {
    MicroPrintf("Compression not supported with INT4 tensors");
    return kAnetRuntimeError;
  }
  data->weights_scratch_index =
      micro_context->AllocateDecompressionScratchBuffer(
          node, kFullyConnectedWeightsTensor);
  data->bias_scratch_index = micro_context->AllocateDecompressionScratchBuffer(
      node, kFullyConnectedBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  if (bias != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(bias);
  }
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus FullyConnectedEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  const auto* params =
      static_cast<const AnetRuntimeFullyConnectedParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kFullyConnectedOutputTensor);

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* weights_comp_td =
      micro_context->GetTensorCompressionData(node,
                                              kFullyConnectedWeightsTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kFullyConnectedBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const auto& data =
      *(static_cast<const OpDataFullyConnected*>(node->user_data));

  // Checks in Prepare ensure input, output and filter types are all the same.
  switch (input->type) {
    case kAnetRuntimeFloat32: {
      anet_runtime::micro::reference_ops::FullyConnected(
          FullyConnectedParamsFloat(params->activation),
          anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<float>(micro_context, filter,
                                              weights_comp_td,
                                              data.weights_scratch_index),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<float>(
              micro_context, bias, bias_comp_td, data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<float>(filter),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<float>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output));
      break;
    }

    case kAnetRuntimeInt8: {
      switch (filter->type) {
        case kAnetRuntimeInt4: {
          int8_t* unpacked_filter_data = static_cast<int8_t*>(
              context->GetScratchBuffer(context, data.filter_buffer_index));
          anet_runtime::micro::tensor_utils::UnpackDenseInt4IntoInt8(
              anet_runtime::micro::GetTensorData<int8_t>(filter),
              anet_runtime::micro::GetTensorShape(filter).FlatSize(),
              unpacked_filter_data);
          anet_runtime::micro::reference_integer_ops::FullyConnected(
              FullyConnectedParamsQuantized(data),
              anet_runtime::micro::GetTensorShape(input),
              anet_runtime::micro::GetTensorData<int8_t>(input),
              anet_runtime::micro::GetTensorShape(filter), unpacked_filter_data,
              anet_runtime::micro::GetTensorShape(bias),
              anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
              anet_runtime::micro::GetTensorShape(output),
              anet_runtime::micro::GetTensorData<int8_t>(output));
          break;
        }
        case kAnetRuntimeInt8: {
          data.is_per_channel
              ? anet_runtime::micro::reference_integer_ops::FullyConnectedPerChannel(
                    FullyConnectedParamsQuantized(data),
                    data.per_channel_output_multiplier,
                    reinterpret_cast<const int*>(data.per_channel_output_shift),
                    anet_runtime::micro::GetTensorShape(input),
                    anet_runtime::micro::GetTensorData<int8_t>(input),
                    anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
                    anet_runtime::micro::GetTensorData<int8_t>(
                        micro_context, filter, weights_comp_td,
                        data.weights_scratch_index),
                    anet_runtime::micro::GetTensorShape(bias),
                    anet_runtime::micro::GetOptionalTensorData<int32_t>(
                        micro_context, bias, bias_comp_td,
                        data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
                    anet_runtime::micro::GetTensorData<int8_t>(filter),
                    anet_runtime::micro::GetTensorShape(bias),
                    anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
                    anet_runtime::micro::GetTensorShape(output),
                    anet_runtime::micro::GetTensorData<int8_t>(output))
              : anet_runtime::micro::reference_integer_ops::FullyConnected(
                    FullyConnectedParamsQuantized(data),
                    anet_runtime::micro::GetTensorShape(input),
                    anet_runtime::micro::GetTensorData<int8_t>(input),
                    anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
                    anet_runtime::micro::GetTensorData<int8_t>(
                        micro_context, filter, weights_comp_td,
                        data.weights_scratch_index),
                    anet_runtime::micro::GetTensorShape(bias),
                    anet_runtime::micro::GetOptionalTensorData<int32_t>(
                        micro_context, bias, bias_comp_td,
                        data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
                    anet_runtime::micro::GetTensorData<int8_t>(filter),
                    anet_runtime::micro::GetTensorShape(bias),
                    anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
                    anet_runtime::micro::GetTensorShape(output),
                    anet_runtime::micro::GetTensorData<int8_t>(output));
          break;
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      AnetRuntimeTypeGetName(filter->type), input->type);
          return kAnetRuntimeError;
        }
      }
      break;
    }

    case kAnetRuntimeInt16: {
      switch (filter->type) {
        case kAnetRuntimeInt8: {
          const bool requires_int32_accum =
              (bias != nullptr && bias->type == kAnetRuntimeInt32) ||
              (bias == nullptr && params->quantized_bias_type == kAnetRuntimeInt32);
          if (requires_int32_accum) {
            data.is_per_channel
                ? anet_runtime::micro::reference_integer_ops::
                      FullyConnectedPerChannel(
                          FullyConnectedParamsQuantized(data),
                          data.per_channel_output_multiplier,
                          reinterpret_cast<const int*>(
                              data.per_channel_output_shift),
                          anet_runtime::micro::GetTensorShape(input),
                          anet_runtime::micro::GetTensorData<int16_t>(input),
                          anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
                          anet_runtime::micro::GetTensorData<int8_t>(
                              micro_context, filter, weights_comp_td,
                              data.weights_scratch_index),
                          anet_runtime::micro::GetTensorShape(bias),
                          anet_runtime::micro::GetOptionalTensorData<int32_t>(
                              micro_context, bias, bias_comp_td,
                              data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
                          anet_runtime::micro::GetTensorData<int8_t>(filter),
                          anet_runtime::micro::GetTensorShape(bias),
                          anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
                          anet_runtime::micro::GetTensorShape(output),
                          anet_runtime::micro::GetTensorData<int16_t>(output))
                : anet_runtime::micro::reference_integer_ops::FullyConnected(
                      FullyConnectedParamsQuantized(data),
                      anet_runtime::micro::GetTensorShape(input),
                      anet_runtime::micro::GetTensorData<int16_t>(input),
                      anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
                      anet_runtime::micro::GetTensorData<int8_t>(
                          micro_context, filter, weights_comp_td,
                          data.weights_scratch_index),
                      anet_runtime::micro::GetTensorShape(bias),
                      anet_runtime::micro::GetOptionalTensorData<int32_t>(
                          micro_context, bias, bias_comp_td,
                          data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
                      anet_runtime::micro::GetTensorData<int8_t>(filter),
                      anet_runtime::micro::GetTensorShape(bias),
                      anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
                      anet_runtime::micro::GetTensorShape(output),
                      anet_runtime::micro::GetTensorData<int16_t>(output));
          } else {
            data.is_per_channel
                ? anet_runtime::micro::reference_integer_ops::
                      FullyConnectedPerChannel(
                          FullyConnectedParamsQuantized(data),
                          data.per_channel_output_multiplier,
                          reinterpret_cast<const int*>(
                              data.per_channel_output_shift),
                          anet_runtime::micro::GetTensorShape(input),
                          anet_runtime::micro::GetTensorData<int16_t>(input),
                          anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
                          anet_runtime::micro::GetTensorData<int8_t>(
                              micro_context, filter, weights_comp_td,
                              data.weights_scratch_index),
                          anet_runtime::micro::GetTensorShape(bias),
                          anet_runtime::micro::GetOptionalTensorData<int64_t>(
                              micro_context, bias, bias_comp_td,
                              data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
                          anet_runtime::micro::GetTensorData<int8_t>(filter),
                          anet_runtime::micro::GetTensorShape(bias),
                          anet_runtime::micro::GetOptionalTensorData<int64_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
                          anet_runtime::micro::GetTensorShape(output),
                          anet_runtime::micro::GetTensorData<int16_t>(output))
                : anet_runtime::micro::reference_integer_ops::FullyConnected(
                      FullyConnectedParamsQuantized(data),
                      anet_runtime::micro::GetTensorShape(input),
                      anet_runtime::micro::GetTensorData<int16_t>(input),
                      anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
                      anet_runtime::micro::GetTensorData<int8_t>(
                          micro_context, filter, weights_comp_td,
                          data.weights_scratch_index),
                      anet_runtime::micro::GetTensorShape(bias),
                      anet_runtime::micro::GetOptionalTensorData<int64_t>(
                          micro_context, bias, bias_comp_td,
                          data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
                      anet_runtime::micro::GetTensorData<int8_t>(filter),
                      anet_runtime::micro::GetTensorShape(bias),
                      anet_runtime::micro::GetOptionalTensorData<int64_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
                      anet_runtime::micro::GetTensorShape(output),
                      anet_runtime::micro::GetTensorData<int16_t>(output));
          }
          break;
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      AnetRuntimeTypeGetName(filter->type), input->type);
          return kAnetRuntimeError;
        }
      }
      break;
    }

    default: {
      MicroPrintf("Input type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(input->type), input->type);
      return kAnetRuntimeError;
    }
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED() {
  return anet_runtime::micro::RegisterOp(FullyConnectedInit, FullyConnectedPrepare,
                                   FullyConnectedEval);
}

}  // namespace micro
}  // namespace anet_runtime
