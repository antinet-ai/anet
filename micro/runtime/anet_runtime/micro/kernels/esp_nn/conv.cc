#include "anet_runtime/micro/kernels/conv.h"

#include "anet_runtime/micro/c/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/reference/conv.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/conv.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_log.h"

#include <esp_timer.h>

#if ESP_NN
#include <esp_nn.h>
#endif


long long conv_total_time = 0;

namespace anet_runtime {
namespace micro {
namespace {

struct NodeData {
  OpDataConv op_data;
#if ESP_NN
  int buffer_idx;
#endif
};

static void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  ANET_RUNTIME_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(NodeData));
}

static AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  NodeData* data = static_cast<NodeData*>(node->user_data);
  const auto& params =
      *(static_cast<const AnetRuntimeConvParams*>(node->builtin_data));

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kConvOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kConvInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter =
      micro_context->AllocateTempInputTensor(node, kConvWeightsTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);

  // Check input channels matching filter
  const int input_channels = input->dims->data[3];
  const int filter_input_channels = filter->dims->data[3];
  ANET_RUNTIME_ENSURE(context, filter_input_channels > 0);
  ANET_RUNTIME_ENSURE_EQ(context, input_channels % filter_input_channels, 0);
  // Grouped conv: every group needs the same number of output channels.
  ANET_RUNTIME_ENSURE_EQ(context,
                    output->dims->data[3] %
                        (input_channels / filter_input_channels),
                    0);

  ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_MSG(
      context,
      (input->type == kAnetRuntimeFloat32 && filter->type == kAnetRuntimeFloat32) ||
          (input->type == kAnetRuntimeInt16 && filter->type == kAnetRuntimeInt8) ||
          (input->type == kAnetRuntimeInt8 &&
           (filter->type == kAnetRuntimeInt4 || filter->type == kAnetRuntimeInt8)),
      "Hybrid models are not supported on Antinet micro runtime.");

  const int input_width = input->dims->data[2];
  const int input_height = input->dims->data[1];
  const int filter_width = filter->dims->data[2];
  const int filter_height = filter->dims->data[1];
  const int output_width = output->dims->data[2];
  const int output_height = output->dims->data[1];

  // Dynamically allocate per-channel quantization parameters.
  const int num_channels = filter->dims->data[kConvQuantizedDimension];
  data->op_data.per_channel_output_multiplier =
      static_cast<int32_t*>(context->AllocatePersistentBuffer(
          context, num_channels * sizeof(int32_t)));
  data->op_data.per_channel_output_shift =
      static_cast<int32_t*>(context->AllocatePersistentBuffer(
          context, num_channels * sizeof(int32_t)));

  // All per-channel quantized tensors need valid zero point and scale arrays.
  if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_EQ(context, filter->quantization.type,
                      kAnetRuntimeAffineQuantization);

    const auto* affine_quantization =
        static_cast<AnetRuntimeAffineQuantization*>(filter->quantization.params);
    ANET_RUNTIME_DCHECK(affine_quantization != nullptr);
    ANET_RUNTIME_DCHECK(affine_quantization->scale != nullptr);
    ANET_RUNTIME_DCHECK(affine_quantization->zero_point != nullptr);

    ANET_RUNTIME_ENSURE(context,
                   affine_quantization->scale->size == 1 ||
                       affine_quantization->scale->size ==
                           filter->dims->data[kConvQuantizedDimension]);
  }

  ANET_RUNTIME_ENSURE_STATUS(CalculateOpDataConv(
      context, node, params, input_width, input_height, filter_width,
      filter_height, output_width, output_height, input->type, &data->op_data));

  if (filter->type == kAnetRuntimeInt4) {
    int filter_size =
        RuntimeShape(filter->dims->size,
                     reinterpret_cast<const int32_t*>(filter->dims->data))
            .FlatSize();
    context->RequestScratchBufferInArena(context, filter_size,
                                         &data->op_data.filter_buffer_index);
  }

#if ESP_NN
  if (input->type == kAnetRuntimeInt8) {
    data_dims_t input_dims =  {
                                .width = input_width, .height = input_height,
                                .channels = input_channels, .extra = 1
                              };
    data_dims_t output_dims = {
                                .width = output_width, .height = output_height,
                                .channels = output->dims->data[3], .extra = 1
                              };
    data_dims_t filter_dims = {
                                .width = filter_width, .height = filter_height,
                                .channels = filter->dims->data[3], .extra = 0
                              };
    conv_params_t conv_params = {
                                  .in_offset = 0, .out_offset = 0,
                                  .stride = {params.stride_width, params.stride_height},
                                  .padding = {data->op_data.padding.width, data->op_data.padding.height},
                                  .dilation = {0, 0}, .activation = {-128, 127}
                                };

    int scratch_buf_size = esp_nn_get_conv_scratch_size(
        &input_dims, &filter_dims, &output_dims, &conv_params);
    if (scratch_buf_size > 0) {
      ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, scratch_buf_size, &data->buffer_idx));
    } else {
      data->buffer_idx = -1;
    }
  }
#endif

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);

  return kAnetRuntimeOk;
}

#if ESP_NN
// Fixed-point per-channel-quantization convolution Int8 function wrapper.
inline void EvalQuantizedPerChannel(
    AnetRuntimeContext* context, AnetRuntimeNode* node, const AnetRuntimeConvParams& params,
    const NodeData& data, const AnetRuntimeEvalTensor* input,
    const AnetRuntimeEvalTensor* filter, const AnetRuntimeEvalTensor* bias,
    AnetRuntimeEvalTensor* output) {
  const int dilation_width_factor = params.dilation_width_factor;
  const int dilation_height_factor = params.dilation_height_factor;

  if (dilation_width_factor == 1 && dilation_height_factor == 1) {
    // Get parameters.
    RuntimeShape filter_shape = anet_runtime::micro::GetTensorShape(filter);
    RuntimeShape input_shape = anet_runtime::micro::GetTensorShape(input);
    RuntimeShape output_shape = anet_runtime::micro::GetTensorShape(output);
    RuntimeShape bias_shape = anet_runtime::micro::GetTensorShape(bias);

    const int8_t *input_data = anet_runtime::micro::GetTensorData<int8_t>(input);
    int8_t *output_data = anet_runtime::micro::GetTensorData<int8_t>(output);

    const int32_t input_offset = -data.op_data.input_zero_point;
    const int32_t output_offset = data.op_data.output_zero_point;
    const int stride_width = params.stride_width;
    const int stride_height = params.stride_height;
    const int pad_width = data.op_data.padding.width;
    const int pad_height = data.op_data.padding.height;

    const int input_height = input_shape.Dims(1);
    const int input_width = input_shape.Dims(2);
    const int filter_height = filter_shape.Dims(1);
    const int filter_width = filter_shape.Dims(2);
    const int output_height = output_shape.Dims(1);
    const int output_width = output_shape.Dims(2);

    // Set min and max value of the output.
    const int32_t activation_min = data.op_data.output_activation_min;
    const int32_t activation_max = data.op_data.output_activation_max;

    // Consistency check.
    ANET_RUNTIME_DCHECK_LE(activation_min, activation_max);
    ANET_RUNTIME_DCHECK_EQ(input_shape.DimensionsCount(), 4);
    ANET_RUNTIME_DCHECK_EQ(filter_shape.DimensionsCount(), 4);
    ANET_RUNTIME_DCHECK_EQ(output_shape.DimensionsCount(), 4);
    const int batch_size = MatchingDim(input_shape, 0, output_shape, 0);
    /* No MatchingDim here: grouped conv has filter_ch < input_ch, and esp-nn
     * >=1.2.3 falls back to ansi for it internally (filter channels are passed
     * via filter_dims.channels below). */
    const int input_depth = input_shape.Dims(3);
    const int output_depth = MatchingDim(filter_shape, 0, output_shape, 3);

    if (bias != nullptr) {
      ANET_RUNTIME_DCHECK_EQ(bias_shape.FlatSize(), output_depth);
    }

    void *scratch_buf = NULL;
    if (data.buffer_idx > -1) {
      scratch_buf = context->GetScratchBuffer(context, data.buffer_idx);
    }
    esp_nn_set_conv_scratch_buf(scratch_buf);

    const int input_size = input_width * input_height * input_depth;
    const int output_size = output_width * output_height * output_depth;

    data_dims_t input_dims =  {
                                .width = input_width, .height = input_height,
                                .channels = input_depth, .extra = 1
                              };
    data_dims_t output_dims = {
                                .width = output_width, .height = output_height,
                                .channels = output_depth, .extra = 1
                              };
    data_dims_t filter_dims = {
                                .width = filter_width, .height = filter_height,
                                .channels = filter->dims->data[3], .extra = 0
                              };
    conv_params_t conv_params = {
                                  .in_offset = input_offset, .out_offset = output_offset,
                                  .stride = {stride_width, stride_height},
                                  .padding = {pad_width, pad_height},
                                  .dilation = {0, 0},
                                  .activation = {activation_min, activation_max}
                                };
    quant_data_t quant_data = {
                                .shift = data.op_data.per_channel_output_shift,
                                .mult = data.op_data.per_channel_output_multiplier
                              };

    for (int i_batch = 0; i_batch < batch_size; i_batch++) {
      esp_nn_conv_s8(&input_dims, input_data + i_batch * input_size,
                     &filter_dims, anet_runtime::micro::GetTensorData<int8_t>(filter),
                     anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
                     &output_dims, output_data + i_batch * output_size,
                     &conv_params, &quant_data);
    }
  } else {
    reference_integer_ops::ConvPerChannel(
        ConvParamsQuantized(params, data.op_data),
        data.op_data.per_channel_output_multiplier,
        data.op_data.per_channel_output_shift,
        anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int8_t>(input),
        anet_runtime::micro::GetTensorShape(filter),
        anet_runtime::micro::GetTensorData<int8_t>(filter),
        anet_runtime::micro::GetTensorShape(bias),
        anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int8_t>(output));
  }
}
#endif

static AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kConvInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kConvWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 3)
          ? anet_runtime::micro::GetEvalInput(context, node, kConvBiasTensor)
          : nullptr;
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kConvOutputTensor);

  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  const auto& params =
      *(reinterpret_cast<AnetRuntimeConvParams*>(node->builtin_data));
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const auto& data = *(static_cast<const NodeData*>(node->user_data));

  long long start_time = esp_timer_get_time();
  switch (input->type) {  // Already know in/out types are same.
    case kAnetRuntimeFloat32: {
      anet_runtime::micro::reference_ops::Conv(
          ConvParamsFloat(params, data.op_data),
          anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(filter),
          anet_runtime::micro::GetTensorData<float>(filter),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<float>(bias),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output),
          anet_runtime::micro::GetTensorShape(nullptr), nullptr);
      break;
    }
    case kAnetRuntimeInt16: {
      if (bias == nullptr || bias->type == kAnetRuntimeInt32) {
        reference_integer_ops::ConvPerChannel(
            ConvParamsQuantized(params, data.op_data),
            data.op_data.per_channel_output_multiplier,
            data.op_data.per_channel_output_shift,
            anet_runtime::micro::GetTensorShape(input),
            anet_runtime::micro::GetTensorData<int16_t>(input),
            anet_runtime::micro::GetTensorShape(filter),
            anet_runtime::micro::GetTensorData<int8_t>(filter),
            anet_runtime::micro::GetTensorShape(bias),
            anet_runtime::micro::GetOptionalTensorData<std::int32_t>(bias),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int16_t>(output));
      } else if (bias->type == kAnetRuntimeInt64) {
        reference_integer_ops::ConvPerChannel(
            ConvParamsQuantized(params, data.op_data),
            data.op_data.per_channel_output_multiplier,
            data.op_data.per_channel_output_shift,
            anet_runtime::micro::GetTensorShape(input),
            anet_runtime::micro::GetTensorData<int16_t>(input),
            anet_runtime::micro::GetTensorShape(filter),
            anet_runtime::micro::GetTensorData<int8_t>(filter),
            anet_runtime::micro::GetTensorShape(bias),
            anet_runtime::micro::GetOptionalTensorData<std::int64_t>(bias),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int16_t>(output));
      } else {
        MicroPrintf("Bias type %s (%d) not supported.",
                    AnetRuntimeTypeGetName(bias->type), bias->type);
        return kAnetRuntimeError;
      }
      break;
    }
    case kAnetRuntimeInt8: {
      switch (filter->type) {
        case kAnetRuntimeInt4: {
          int8_t* unpacked_filter_data = static_cast<int8_t*>(
              context->GetScratchBuffer(context, data.op_data.filter_buffer_index));
          anet_runtime::micro::tensor_utils::UnpackDenseInt4IntoInt8(
              anet_runtime::micro::GetTensorData<int8_t>(filter),
              anet_runtime::micro::GetTensorShape(filter).FlatSize(),
              unpacked_filter_data);
          reference_integer_ops::ConvPerChannel(
              ConvParamsQuantized(params, data.op_data),
              data.op_data.per_channel_output_multiplier,
              data.op_data.per_channel_output_shift,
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
#if ESP_NN
          EvalQuantizedPerChannel(context, node, params, data, input, filter,
                                  bias, output);
#else
          reference_integer_ops::ConvPerChannel(
              ConvParamsQuantized(params, data.op_data),
              data.op_data.per_channel_output_multiplier,
              data.op_data.per_channel_output_shift,
              anet_runtime::micro::GetTensorShape(input),
              anet_runtime::micro::GetTensorData<int8_t>(input),
              anet_runtime::micro::GetTensorShape(filter),
              anet_runtime::micro::GetTensorData<int8_t>(filter),
              anet_runtime::micro::GetTensorShape(bias),
              anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
              anet_runtime::micro::GetTensorShape(output),
              anet_runtime::micro::GetTensorData<int8_t>(output));
#endif
        break;
        }
        default:
          MicroPrintf("Weight type %s (%d) not supported.",
                      AnetRuntimeTypeGetName(filter->type), filter->type);
          return kAnetRuntimeError;
      }
      break;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }
  long long time_this_instance = esp_timer_get_time() - start_time;
  conv_total_time += time_this_instance;
  // printf("time this conv instance: %llu\n", time_this_instance / 1000);
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_CONV_2D() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
