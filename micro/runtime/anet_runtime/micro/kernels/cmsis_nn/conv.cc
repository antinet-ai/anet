#include "anet_runtime/micro/kernels/conv.h"

#include "arm_nnfunctions.h"
#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/conv.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

struct OpData {
  OpDataConv reference_op_data;

  // Index to buffer for optimizations if applicable.
  int buffer_idx;
};

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  int32_t buf_size = 0;
  const auto& params =
      *(static_cast<const AnetRuntimeConvParams*>(node->builtin_data));
  OpData* data = static_cast<OpData*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kConvInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter =
      micro_context->AllocateTempInputTensor(node, kConvWeightsTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kConvOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* bias =
      micro_context->AllocateTempOutputTensor(node, kConvBiasTensor);
  AnetRuntimeType bias_type = bias != nullptr ? bias->type : kAnetRuntimeNoType;

  ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_MSG(context,
                     input->type == kAnetRuntimeFloat32 ||
                         input->type == kAnetRuntimeInt16 ||
                         input->type == kAnetRuntimeInt8,
                     "Input data type not supported");
  ANET_RUNTIME_ENSURE_MSG(
      context,
      (input->type == kAnetRuntimeFloat32 && filter->type == kAnetRuntimeFloat32) ||
          (input->type == kAnetRuntimeInt16 && filter->type == kAnetRuntimeInt8) ||
          (input->type == kAnetRuntimeInt8 &&
           (filter->type == kAnetRuntimeInt4 || filter->type == kAnetRuntimeInt8)),
      "Hybrid models are not supported on Antinet micro runtime.");

  // Consistency check tensor dims
  // Dimensionality
  ANET_RUNTIME_ENSURE_EQ(context, input->dims->size, 4);
  ANET_RUNTIME_ENSURE_EQ(context, filter->dims->size, 4);
  ANET_RUNTIME_ENSURE_EQ(context, output->dims->size, 4);
  // Equal batch size in input and output
  ANET_RUNTIME_ENSURE_EQ(context, input->dims->data[0], output->dims->data[0]);
  // Input channels should be an even multiple of filter channels
  ANET_RUNTIME_ENSURE(context, filter->dims->data[3] > 0);
  ANET_RUNTIME_ENSURE_EQ(context, input->dims->data[3] % filter->dims->data[3], 0);
  // Output channels should be an even multiple of the number of groups
  const int groups = input->dims->data[3] / filter->dims->data[3];
  ANET_RUNTIME_ENSURE(context, groups > 0);
  ANET_RUNTIME_ENSURE_EQ(context, output->dims->data[3] % groups, 0);
  ANET_RUNTIME_ENSURE_EQ(context, filter->dims->data[0], output->dims->data[3]);
  // Bias size equal to output channels
  if (bias != nullptr) {
    ANET_RUNTIME_ENSURE_EQ(context, bias->dims->size, 4);
    const int bias_size = NumElements(bias->dims);
    ANET_RUNTIME_ENSURE_EQ(context, bias_size, output->dims->data[3]);
  }

  // Initialize cmsis_nn dimensions
  cmsis_nn_dims input_dims;
  input_dims.n = input->dims->data[0];
  input_dims.h = input->dims->data[1];
  input_dims.w = input->dims->data[2];
  input_dims.c = input->dims->data[3];

  cmsis_nn_dims filter_dims;
  filter_dims.n = 1;
  filter_dims.h = filter->dims->data[1];
  filter_dims.w = filter->dims->data[2];
  filter_dims.c = filter->dims->data[3];

  cmsis_nn_dims output_dims;
  output_dims.n = output->dims->data[0];
  output_dims.h = output->dims->data[1];
  output_dims.w = output->dims->data[2];
  output_dims.c = output->dims->data[3];

  if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) {
    const int num_channels = filter->dims->data[kConvQuantizedDimension];
    data->reference_op_data.per_channel_output_multiplier =
        static_cast<int32_t*>(context->AllocatePersistentBuffer(
            context, num_channels * sizeof(int32_t)));
    data->reference_op_data.per_channel_output_shift =
        static_cast<int32_t*>(context->AllocatePersistentBuffer(
            context, num_channels * sizeof(int32_t)));
  }

  ANET_RUNTIME_ENSURE_STATUS(CalculateOpDataConv(
      context, node, params, input_dims.w, input_dims.h, filter_dims.w,
      filter_dims.h, output_dims.w, output_dims.h, input->type,
      &data->reference_op_data));

  // CMSIS_NN allows INT64 or nullptr bias data pointer
  if (input->type == kAnetRuntimeInt8 ||
      (input->type == kAnetRuntimeInt16 &&
       (bias_type == kAnetRuntimeInt64 || bias_type == kAnetRuntimeNoType))) {
    // Initialize cmsis_nn convolution parameters
    cmsis_nn_conv_params conv_params;
    conv_params.input_offset = -input->params.zero_point;
    conv_params.output_offset = output->params.zero_point;
    conv_params.stride.h = params.stride_height;
    conv_params.stride.w = params.stride_width;
    conv_params.dilation.h = params.dilation_height_factor;
    conv_params.dilation.w = params.dilation_width_factor;
    conv_params.padding.h = data->reference_op_data.padding.height;
    conv_params.padding.w = data->reference_op_data.padding.width;
    conv_params.activation.min = data->reference_op_data.output_activation_min;
    conv_params.activation.max = data->reference_op_data.output_activation_max;

    if (input->type == kAnetRuntimeInt8) {
      buf_size = arm_convolve_wrapper_s8_get_buffer_size(
          &conv_params, &input_dims, &filter_dims, &output_dims);
    } else if (input->type == kAnetRuntimeInt16) {
      ANET_RUNTIME_ENSURE_EQ(context, input->params.zero_point, 0);
      ANET_RUNTIME_ENSURE_EQ(context, output->params.zero_point, 0);
      buf_size = arm_convolve_wrapper_s16_get_buffer_size(
          &conv_params, &input_dims, &filter_dims, &output_dims);
    }

    if (buf_size > 0) {
      ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
          context, buf_size, &data->buffer_idx));
    } else {
      data->buffer_idx = -1;
    }
  }

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  if (bias != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(bias);
  }

  return kAnetRuntimeOk;
}

template <class ActType, class BiasType, class WeigthsType>
arm_cmsis_nn_status convolve_wrapper(
    const cmsis_nn_context* ctx, const cmsis_nn_conv_params* conv_params,
    const cmsis_nn_per_channel_quant_params* quant_params,
    const cmsis_nn_dims* input_dims, const ActType* input,
    const cmsis_nn_dims* filter_dims, const int8_t* filter,
    const cmsis_nn_dims* bias_dims, const BiasType* bias,
    const cmsis_nn_dims* output_dims, ActType* output, WeigthsType weightsT) {
  return ARM_CMSIS_NN_ARG_ERROR;
}

template <>
arm_cmsis_nn_status convolve_wrapper(
    const cmsis_nn_context* ctx, const cmsis_nn_conv_params* conv_params,
    const cmsis_nn_per_channel_quant_params* quant_params,
    const cmsis_nn_dims* input_dims, const int8_t* input,
    const cmsis_nn_dims* filter_dims, const int8_t* filter,
    const cmsis_nn_dims* bias_dims, const int32_t* bias,
    const cmsis_nn_dims* output_dims, int8_t* output, AnetRuntimeType weightsT) {
  if (weightsT == kAnetRuntimeInt8) {
    return arm_convolve_wrapper_s8(ctx, conv_params, quant_params, input_dims,
                                   input, filter_dims, filter, bias_dims, bias,
                                   output_dims, output);
  } else if (weightsT == kAnetRuntimeInt4) {
    return arm_convolve_wrapper_s4(ctx, conv_params, quant_params, input_dims,
                                   input, filter_dims, filter, bias_dims, bias,
                                   output_dims, output);
  } else {
    return ARM_CMSIS_NN_ARG_ERROR;
  }
}

template <>
arm_cmsis_nn_status convolve_wrapper(
    const cmsis_nn_context* ctx, const cmsis_nn_conv_params* conv_params,
    const cmsis_nn_per_channel_quant_params* quant_params,
    const cmsis_nn_dims* input_dims, const int16_t* input,
    const cmsis_nn_dims* filter_dims, const int8_t* filter,
    const cmsis_nn_dims* bias_dims, const int64_t* bias,
    const cmsis_nn_dims* output_dims, int16_t* output, AnetRuntimeType weightsT) {
  const cmsis_nn_bias_data bias_data = {bias, false};

  return arm_convolve_wrapper_s16(ctx, conv_params, quant_params, input_dims,
                                  input, filter_dims, filter, bias_dims,
                                  &bias_data, output_dims, output);
}

template <>
arm_cmsis_nn_status convolve_wrapper(
    const cmsis_nn_context* ctx, const cmsis_nn_conv_params* conv_params,
    const cmsis_nn_per_channel_quant_params* quant_params,
    const cmsis_nn_dims* input_dims, const int16_t* input,
    const cmsis_nn_dims* filter_dims, const int8_t* filter,
    const cmsis_nn_dims* bias_dims, const int32_t* bias,
    const cmsis_nn_dims* output_dims, int16_t* output, AnetRuntimeType weightsT) {
  const cmsis_nn_bias_data bias_data = {bias, true};

  return arm_convolve_wrapper_s16(ctx, conv_params, quant_params, input_dims,
                                  input, filter_dims, filter, bias_dims,
                                  &bias_data, output_dims, output);
}

template <typename ActType, typename BiasType, AnetRuntimeType type>
AnetRuntimeStatus EvalQuantizedPerChannel(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                     const AnetRuntimeConvParams& params,
                                     const OpData& data,
                                     const AnetRuntimeEvalTensor* input,
                                     const AnetRuntimeEvalTensor* filter,
                                     const AnetRuntimeEvalTensor* bias,
                                     AnetRuntimeEvalTensor* output) {
  cmsis_nn_conv_params conv_params;
  conv_params.dilation.h = params.dilation_height_factor;
  conv_params.dilation.w = params.dilation_width_factor;

  // Initialize cmsis_nn convolution parameters
  conv_params.input_offset = -data.reference_op_data.input_zero_point;
  conv_params.output_offset = data.reference_op_data.output_zero_point;
  conv_params.stride.h = params.stride_height;
  conv_params.stride.w = params.stride_width;
  conv_params.padding.h = data.reference_op_data.padding.height;
  conv_params.padding.w = data.reference_op_data.padding.width;
  conv_params.activation.min = data.reference_op_data.output_activation_min;
  conv_params.activation.max = data.reference_op_data.output_activation_max;

  // Initialize cmsis_nn per channel quantization parameters
  cmsis_nn_per_channel_quant_params quant_params;
  quant_params.multiplier = const_cast<int32_t*>(
      data.reference_op_data.per_channel_output_multiplier);
  quant_params.shift =
      const_cast<int32_t*>(data.reference_op_data.per_channel_output_shift);

  // Initialize cmsis_nn dimension structs, consistency is checked in the
  // prepare stage
  cmsis_nn_dims input_dims;
  input_dims.n = input->dims->data[0];
  input_dims.h = input->dims->data[1];
  input_dims.w = input->dims->data[2];
  input_dims.c = input->dims->data[3];

  cmsis_nn_dims filter_dims;
  filter_dims.n = 1;
  filter_dims.h = filter->dims->data[1];
  filter_dims.w = filter->dims->data[2];
  filter_dims.c = filter->dims->data[3];

  cmsis_nn_dims bias_dims;
  bias_dims.n = 1;
  bias_dims.h = 1;
  bias_dims.w = 1;
  bias_dims.c = output->dims->data[3];

  cmsis_nn_dims output_dims;
  output_dims.n = output->dims->data[0];
  output_dims.h = output->dims->data[1];
  output_dims.w = output->dims->data[2];
  output_dims.c = output->dims->data[3];

  // Initialize cmsis_nn context
  cmsis_nn_context ctx;
  ctx.buf = nullptr;
  ctx.size = 0;

  if (data.buffer_idx > -1) {
    ctx.buf = context->GetScratchBuffer(context, data.buffer_idx);
    // Note: ctx.size is currently not used in cmsis_nn.
    // The buffer should be allocated in the prepare function through
    // the corresponding arm_convolve_wrapper_[type]_get_buffer_size
  }

  // arm_convolve_wrapper_[type] dispatches the optimized kernel accordingly
  // with the parameters passed
  ANET_RUNTIME_DCHECK_EQ(
      convolve_wrapper(
          &ctx, &conv_params, &quant_params, &input_dims,
          anet_runtime::micro::GetTensorData<ActType>(input), &filter_dims,
          anet_runtime::micro::GetTensorData<int8_t>(filter), &bias_dims,
          anet_runtime::micro::GetOptionalTensorData<BiasType>(bias), &output_dims,
          anet_runtime::micro::GetTensorData<ActType>(output), type),
      ARM_CMSIS_NN_SUCCESS);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalInt4(AnetRuntimeContext* context, AnetRuntimeNode* node) {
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
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  return EvalQuantizedPerChannel<int8_t, int32_t, kAnetRuntimeInt4>(
      context, node, params, data, input, filter, bias, output);
}

AnetRuntimeStatus EvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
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
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  return EvalQuantizedPerChannel<int8_t, int32_t, kAnetRuntimeInt8>(
      context, node, params, data, input, filter, bias, output);
}

AnetRuntimeStatus EvalInt16x8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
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
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  if (bias != nullptr && bias->type != kAnetRuntimeInt32 &&
      bias->type != kAnetRuntimeInt64) {
    MicroPrintf("Bias type %s (%d) not supported.",
                AnetRuntimeTypeGetName(bias->type), bias->type);
    return kAnetRuntimeError;
  }
  const bool requires_int32_accum =
      (bias != nullptr && bias->type == kAnetRuntimeInt32) ||
      (bias == nullptr && params.quantized_bias_type == kAnetRuntimeInt32);
  if (requires_int32_accum) {
    return EvalQuantizedPerChannel<int16_t, int32_t, kAnetRuntimeInt16>(
        context, node, params, data, input, filter, bias, output);
  } else {
    return EvalQuantizedPerChannel<int16_t, int64_t, kAnetRuntimeInt16>(
        context, node, params, data, input, filter, bias, output);
  }
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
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
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_MSG(
      context,
      input->type == filter->type ||
          (input->type == kAnetRuntimeInt16 && filter->type == kAnetRuntimeInt8) ||
          (input->type == kAnetRuntimeInt8 && filter->type == kAnetRuntimeInt4),
      "Hybrid models are not supported on Antinet micro runtime.");

  switch (input->type) {  // Already know in/out types are same.
    case kAnetRuntimeFloat32: {
      anet_runtime::micro::reference_ops::Conv(
          ConvParamsFloat(params, data.reference_op_data),
          anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(filter),
          anet_runtime::micro::GetTensorData<float>(filter),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<float>(bias),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output), RuntimeShape(), nullptr);
      break;
    }
    case kAnetRuntimeInt8: {
      switch (filter->type) {
        case kAnetRuntimeInt4: {
          return EvalQuantizedPerChannel<int8_t, int32_t, kAnetRuntimeInt4>(
              context, node, params, data, input, filter, bias, output);
        }
        case kAnetRuntimeInt8: {
          return EvalQuantizedPerChannel<int8_t, int32_t, kAnetRuntimeInt8>(
              context, node, params, data, input, filter, bias, output);
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      AnetRuntimeTypeGetName(filter->type), filter->type);
          return kAnetRuntimeError;
        }
      }
      break;
    }
    case kAnetRuntimeInt16: {
      if (bias == nullptr || bias->type == kAnetRuntimeInt32) {
        return EvalQuantizedPerChannel<int16_t, int32_t, kAnetRuntimeInt16>(
            context, node, params, data, input, filter, bias, output);
      } else if (bias->type == kAnetRuntimeInt64) {
        return EvalQuantizedPerChannel<int16_t, int64_t, kAnetRuntimeInt16>(
            context, node, params, data, input, filter, bias, output);
      } else {
        MicroPrintf("Bias type %s (%d) not supported.",
                    AnetRuntimeTypeGetName(bias->type), bias->type);
        return kAnetRuntimeError;
      }
      break;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_CONV_2D() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);
}

ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT4() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, EvalInt4);
}

ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT8() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, EvalInt8);
}

ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT16() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, EvalInt16x8);
}

}  // namespace micro
}  // namespace anet_runtime
