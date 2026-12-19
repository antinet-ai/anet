#include "anet_runtime/micro/kernels/fully_connected.h"

#include "anet_runtime/micro/c/builtin_op_data.h"
#include "anet_runtime/micro/c/common.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/reference/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/fully_connected.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_log.h"

#if ESP_NN
#include <esp_nn.h>
#include "sdkconfig.h"
#endif

#include <esp_timer.h>

long long fc_total_time = 0;

namespace anet_runtime {
namespace micro {
namespace {

void* FullyConnectedInit(AnetRuntimeContext* context, const char* buffer,
                         size_t length) {
  ANET_RUNTIME_DCHECK(context->AllocatePersistentBuffer != nullptr);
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

  if ((input->type == kAnetRuntimeFloat32 && filter->type != kAnetRuntimeFloat32) ||
      (input->type == kAnetRuntimeInt8 &&
       (filter->type != kAnetRuntimeInt8 && filter->type != kAnetRuntimeInt4)) ||
      (input->type == kAnetRuntimeInt16 && filter->type != kAnetRuntimeInt8)) {
    MicroPrintf("Input type: %s with filter type : %s not supported.",
                AnetRuntimeTypeGetName(input->type),
                AnetRuntimeTypeGetName(filter->type));
    return kAnetRuntimeError;
  }

  if (filter->type == kAnetRuntimeInt4) {
    int filter_size =
        RuntimeShape(filter->dims->size,
                     reinterpret_cast<const int32_t*>(filter->dims->data))
            .FlatSize();
    context->RequestScratchBufferInArena(context, filter_size,
                                         &data->filter_buffer_index);
  }

  ANET_RUNTIME_ENSURE_OK(context, CalculateOpDataFullyConnected(
                                 context, params->activation, input->type,
                                 input, filter, bias, output, data));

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

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);

  const auto& data =
      *(static_cast<const OpDataFullyConnected*>(node->user_data));

  long long start_time = esp_timer_get_time();
  // Checks in Prepare ensure input, output and filter types are all the same.
  switch (input->type) {
    case kAnetRuntimeFloat32: {
      anet_runtime::micro::reference_ops::FullyConnected(
          FullyConnectedParamsFloat(params->activation),
          anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(filter),
          anet_runtime::micro::GetTensorData<float>(filter),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<float>(bias),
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
          if (data.is_per_channel) {
#if ESP_NN
            const RuntimeShape& filter_shape = anet_runtime::micro::GetTensorShape(filter);
            const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);

            ANET_RUNTIME_DCHECK_GE(filter_shape.DimensionsCount(), 2);
            ANET_RUNTIME_DCHECK_GE(output_shape.DimensionsCount(), 1);
            const int filter_dim_count = filter_shape.DimensionsCount();
            const int output_dim_count = output_shape.DimensionsCount();
            const int batches = FlatSizeSkipDim(output_shape, output_dim_count - 1);
            const int output_depth = output_shape.Dims(output_dim_count - 1);
            ANET_RUNTIME_DCHECK_LE(output_depth, filter_shape.Dims(filter_dim_count - 2));
            const int accum_depth = filter_shape.Dims(filter_dim_count - 1);

            if (accum_depth > UINT16_MAX || output_depth > UINT16_MAX) {
              // esp-nn's FC entry points take 16-bit sizes; larger layers
              // run the reference kernel.
              anet_runtime::micro::reference_integer_ops::FullyConnectedPerChannel(
                  FullyConnectedParamsQuantized(data),
                  data.per_channel_output_multiplier,
                  reinterpret_cast<const int*>(data.per_channel_output_shift),
                  anet_runtime::micro::GetTensorShape(input),
                  anet_runtime::micro::GetTensorData<int8_t>(input),
                  anet_runtime::micro::GetTensorShape(filter),
                  anet_runtime::micro::GetTensorData<int8_t>(filter),
                  anet_runtime::micro::GetTensorShape(bias),
                  anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
                  anet_runtime::micro::GetTensorShape(output),
                  anet_runtime::micro::GetTensorData<int8_t>(output));
              break;
            }

            const int32_t* bias_data =
                anet_runtime::micro::GetOptionalTensorData<int32_t>(bias);

            const int8_t *input_data = anet_runtime::micro::GetTensorData<int8_t>(input);
            int8_t *output_data = anet_runtime::micro::GetTensorData<int8_t>(output);
            const int8_t *filter_data = anet_runtime::micro::GetTensorData<int8_t>(filter);

#if defined(ESP_NN_HAS_FC_S8_BATCH) && CONFIG_IDF_TARGET_ESP32S3
            // A sequence/attention FC has `batches` rows (e.g. time frames)
            // sharing one filter. Calling the per-row kernel once per row
            // re-walks the whole filter every time (weight-streaming). The
            // batched kernel runs one weight-stationary GEMM instead: filter
            // rows stay cache-resident across rows and the per-channel
            // correction prepass runs once. Bit-identical result.
            // ESP32-S3 only: esp-nn defines ESP_NN_HAS_FC_S8_BATCH on every
            // target but maps it to an optimised kernel only on ESP32-S3; on
            // the others it is the ANSI C kernel, slower than the per-row
            // ESP32-P4 / S31 PIE kernel below.
            esp_nn_fully_connected_per_ch_s8_batch(input_data, -data.input_zero_point,
                                        accum_depth,
                                        filter_data, -data.filter_zero_point,
                                        bias_data, output_data, output_depth,
                                        data.output_zero_point,
                                        data.per_channel_output_shift, data.per_channel_output_multiplier,
                                        data.output_activation_min,
                                        data.output_activation_max, batches);
#else
            for (int b = 0; b < batches; ++b) {
              esp_nn_fully_connected_per_ch_s8(input_data, -data.input_zero_point,
                                        accum_depth,
                                        filter_data, -data.filter_zero_point,
                                        bias_data, output_data, output_depth,
                                        data.output_zero_point,
                                        data.per_channel_output_shift, data.per_channel_output_multiplier,
                                        data.output_activation_min,
                                        data.output_activation_max);
              input_data += accum_depth;
              output_data += output_depth;
            }
#endif
#else
            anet_runtime::micro::reference_integer_ops::FullyConnectedPerChannel(
                FullyConnectedParamsQuantized(data),
                data.per_channel_output_multiplier,
                reinterpret_cast<const int*>(data.per_channel_output_shift),
                anet_runtime::micro::GetTensorShape(input),
                anet_runtime::micro::GetTensorData<int8_t>(input),
                anet_runtime::micro::GetTensorShape(filter),
                anet_runtime::micro::GetTensorData<int8_t>(filter),
                anet_runtime::micro::GetTensorShape(bias),
                anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
                anet_runtime::micro::GetTensorShape(output),
                anet_runtime::micro::GetTensorData<int8_t>(output));
#endif
          } else {
#if ESP_NN
            const RuntimeShape& filter_shape = anet_runtime::micro::GetTensorShape(filter);
            const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);

            ANET_RUNTIME_DCHECK_GE(filter_shape.DimensionsCount(), 2);
            ANET_RUNTIME_DCHECK_GE(output_shape.DimensionsCount(), 1);
            const int filter_dim_count = filter_shape.DimensionsCount();
            const int output_dim_count = output_shape.DimensionsCount();
            const int batches = FlatSizeSkipDim(output_shape, output_dim_count - 1);
            const int output_depth = output_shape.Dims(output_dim_count - 1);
            ANET_RUNTIME_DCHECK_LE(output_depth, filter_shape.Dims(filter_dim_count - 2));
            const int accum_depth = filter_shape.Dims(filter_dim_count - 1);

            if (accum_depth > UINT16_MAX || output_depth > UINT16_MAX) {
              // esp-nn's FC entry points take 16-bit sizes; larger layers
              // run the reference kernel.
              anet_runtime::micro::reference_integer_ops::FullyConnected(
                  FullyConnectedParamsQuantized(data),
                  anet_runtime::micro::GetTensorShape(input),
                  anet_runtime::micro::GetTensorData<int8_t>(input),
                  anet_runtime::micro::GetTensorShape(filter),
                  anet_runtime::micro::GetTensorData<int8_t>(filter),
                  anet_runtime::micro::GetTensorShape(bias),
                  anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
                  anet_runtime::micro::GetTensorShape(output),
                  anet_runtime::micro::GetTensorData<int8_t>(output));
              break;
            }

            const int32_t* bias_data =
                anet_runtime::micro::GetOptionalTensorData<int32_t>(bias);

            const int8_t *input_data = anet_runtime::micro::GetTensorData<int8_t>(input);
            int8_t *output_data = anet_runtime::micro::GetTensorData<int8_t>(output);
            const int8_t *filter_data = anet_runtime::micro::GetTensorData<int8_t>(filter);

            for (int b = 0; b < batches; ++b) {
              esp_nn_fully_connected_s8(input_data, -data.input_zero_point,
                                        accum_depth,
                                        filter_data, -data.filter_zero_point,
                                        bias_data, output_data, output_depth,
                                        data.output_zero_point,
                                        data.output_shift, data.output_multiplier,
                                        data.output_activation_min,
                                        data.output_activation_max);
              input_data += accum_depth;
              output_data += output_depth;
            }
#else
            anet_runtime::micro::reference_integer_ops::FullyConnected(
                FullyConnectedParamsQuantized(data),
                anet_runtime::micro::GetTensorShape(input),
                anet_runtime::micro::GetTensorData<int8_t>(input),
                anet_runtime::micro::GetTensorShape(filter),
                anet_runtime::micro::GetTensorData<int8_t>(filter),
                anet_runtime::micro::GetTensorShape(bias),
                anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
                anet_runtime::micro::GetTensorShape(output),
                anet_runtime::micro::GetTensorData<int8_t>(output));
#endif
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

    case kAnetRuntimeInt16: {
      switch (filter->type) {
        case kAnetRuntimeInt8: {
          // As in the reference kernel: the bias type (or quantized_bias_type when there
          // is no bias) selects the int32 or int64 accumulator, and
          // per-channel quantization its own kernel.
          const bool requires_int32_accum =
              (bias != nullptr && bias->type == kAnetRuntimeInt32) ||
              (bias == nullptr && params->quantized_bias_type == kAnetRuntimeInt32);
          if (requires_int32_accum) {
            data.is_per_channel
                ? anet_runtime::micro::reference_integer_ops::FullyConnectedPerChannel(
                      FullyConnectedParamsQuantized(data),
                      data.per_channel_output_multiplier,
                      reinterpret_cast<const int*>(
                          data.per_channel_output_shift),
                      anet_runtime::micro::GetTensorShape(input),
                      anet_runtime::micro::GetTensorData<int16_t>(input),
                      anet_runtime::micro::GetTensorShape(filter),
                      anet_runtime::micro::GetTensorData<int8_t>(filter),
                      anet_runtime::micro::GetTensorShape(bias),
                      anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
                      anet_runtime::micro::GetTensorShape(output),
                      anet_runtime::micro::GetTensorData<int16_t>(output))
                : anet_runtime::micro::reference_integer_ops::FullyConnected(
                      FullyConnectedParamsQuantized(data),
                      anet_runtime::micro::GetTensorShape(input),
                      anet_runtime::micro::GetTensorData<int16_t>(input),
                      anet_runtime::micro::GetTensorShape(filter),
                      anet_runtime::micro::GetTensorData<int8_t>(filter),
                      anet_runtime::micro::GetTensorShape(bias),
                      anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
                      anet_runtime::micro::GetTensorShape(output),
                      anet_runtime::micro::GetTensorData<int16_t>(output));
          } else {
            data.is_per_channel
                ? anet_runtime::micro::reference_integer_ops::FullyConnectedPerChannel(
                      FullyConnectedParamsQuantized(data),
                      data.per_channel_output_multiplier,
                      reinterpret_cast<const int*>(
                          data.per_channel_output_shift),
                      anet_runtime::micro::GetTensorShape(input),
                      anet_runtime::micro::GetTensorData<int16_t>(input),
                      anet_runtime::micro::GetTensorShape(filter),
                      anet_runtime::micro::GetTensorData<int8_t>(filter),
                      anet_runtime::micro::GetTensorShape(bias),
                      anet_runtime::micro::GetOptionalTensorData<int64_t>(bias),
                      anet_runtime::micro::GetTensorShape(output),
                      anet_runtime::micro::GetTensorData<int16_t>(output))
                : anet_runtime::micro::reference_integer_ops::FullyConnected(
                      FullyConnectedParamsQuantized(data),
                      anet_runtime::micro::GetTensorShape(input),
                      anet_runtime::micro::GetTensorData<int16_t>(input),
                      anet_runtime::micro::GetTensorShape(filter),
                      anet_runtime::micro::GetTensorData<int8_t>(filter),
                      anet_runtime::micro::GetTensorShape(bias),
                      anet_runtime::micro::GetOptionalTensorData<int64_t>(bias),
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
  fc_total_time += esp_timer_get_time() - start_time;
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED() {
  return anet_runtime::micro::RegisterOp(FullyConnectedInit, FullyConnectedPrepare,
                                   FullyConnectedEval);
}

ANET_MICRO_RUNTIMEInferenceRegistration RegisterInference_FULLY_CONNECTED() {
  return anet_runtime::micro::RegisterOp(FullyConnectedEval);
}

}  // namespace micro
}  // namespace anet_runtime
