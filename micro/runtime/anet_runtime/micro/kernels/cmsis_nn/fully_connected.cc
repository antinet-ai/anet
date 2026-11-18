#include "anet_runtime/micro/kernels/internal/reference/fully_connected.h"

#include "arm_nnfunctions.h"
#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

struct OpData {
  OpDataFullyConnected reference_op_data;

  // Index to buffers for optimizations if applicable.
  int buffer_conv_1x1_idx;
  int buffer_idx;

  int32_t* kernel_sums;

  int32_t batches;
  int32_t accum_depth;
  int32_t output_depth;
};

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  OpData* data = static_cast<OpData*>(node->user_data);
  const auto params =
      static_cast<const AnetRuntimeFullyConnectedParams*>(node->builtin_data);

  MicroContext* micro_context = GetMicroContext(context);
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

  ANET_RUNTIME_ENSURE_STATUS(
      CheckFullyConnectedShapes(context, input, filter, bias, output));

  const RuntimeShape filter_shape = GetTensorShape(filter);
  const RuntimeShape output_shape = GetTensorShape(output);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int output_dim_count = output_shape.DimensionsCount();

  ANET_RUNTIME_DCHECK_GE(output_dim_count, 2);
  ANET_RUNTIME_DCHECK_LE(output_dim_count, 4);

  cmsis_nn_dims filter_dims;
  filter_dims.n = filter_shape.Dims(filter_dim_count - 1);
  filter_dims.h = 1;
  filter_dims.w = 1;
  filter_dims.c = output_shape.Dims(output_dim_count - 1);

  data->accum_depth = filter_shape.Dims(filter_dim_count - 1);
  data->batches = FlatSizeSkipDim(output_shape, output_dim_count - 1);
  data->output_depth = output_shape.Dims(output_dim_count - 1);

  // Set buffer index to a reset value
  data->buffer_idx = -1;
  data->buffer_conv_1x1_idx = -1;

  ANET_RUNTIME_ENSURE_STATUS(CalculateOpDataFullyConnected(
      context, params->activation, input->type, input, filter, bias, output,
      &(data->reference_op_data)));

  //  Currently only Int8 is supported for per channel quantization.
  ANET_RUNTIME_ENSURE(
      context, !data->reference_op_data.is_per_channel ||
                   (data->reference_op_data.is_per_channel &&
                    input->type == kAnetRuntimeInt8 && filter->type != kAnetRuntimeInt4));

  int32_t buf_size = 0;

  if (input->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_EQ(context, input->params.zero_point, 0);
    ANET_RUNTIME_ENSURE_EQ(context, output->params.zero_point, 0);
    buf_size = arm_fully_connected_s16_get_buffer_size(&filter_dims);
  } else if (input->type == kAnetRuntimeInt8 && filter->type != kAnetRuntimeInt4) {
    const bool is_conv_1x1_possible =
        output_dim_count > 2 && data->accum_depth % 4 == 0;

    if (is_conv_1x1_possible) {
      // In case per tensor quantization we use a scratch buffer to fake
      // conv1x1 per channel quantization.
      if (!data->reference_op_data.is_per_channel) {
        const int total_per_channel_quantization_size =
            data->output_depth * sizeof(int32_t) * 2;
        ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
            context, total_per_channel_quantization_size,
            &data->buffer_conv_1x1_idx));
      }

      cmsis_nn_dims input_dims;
      input_dims.n = data->batches;
      input_dims.h = 1;
      input_dims.w = 1;
      input_dims.c = data->accum_depth;
      buf_size = arm_convolve_1x1_s8_fast_get_buffer_size(&input_dims);
    } else if (input->type == kAnetRuntimeInt8) {
      buf_size = arm_fully_connected_s8_get_buffer_size(&filter_dims);

      data->kernel_sums = nullptr;

#if defined(KERNELS_OPTIMIZED_FOR_SPEED)
      if (buf_size > 0 && IsConstantTensor(filter) &&
          (bias == nullptr || IsConstantTensor(bias))) {
        const int8_t* filter_data = GetTensorData<const int8_t>(filter);
        const int32_t input_offset = -data->reference_op_data.input_zero_point;
        const int32_t filter_offset =
            -data->reference_op_data.filter_zero_point;

        data->kernel_sums = static_cast<int32_t*>(
            context->AllocatePersistentBuffer(context, buf_size));

        arm_vector_sum_s8(data->kernel_sums, filter_dims.n, data->output_depth,
                          filter_data, input_offset, filter_offset,
                          anet_runtime::micro::GetTensorData<int32_t>(bias));

        // Do not request a scratch buffer since using persistent memory
        buf_size = 0;
      }
#endif
    }
  }

  if (buf_size > 0) {
    ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, buf_size, &data->buffer_idx));
  }

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  if (bias != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(bias);
  }

  return kAnetRuntimeOk;
}

void PopulateCommonParams(AnetRuntimeContext* context,
                          cmsis_nn_per_tensor_quant_params* const quant_params,
                          cmsis_nn_dims* const input_dims,
                          cmsis_nn_dims* const filter_dims,
                          cmsis_nn_dims* const bias_dims,
                          cmsis_nn_dims* const output_dims,
                          cmsis_nn_context* const ctx, const OpData& data) {
  quant_params->multiplier = data.reference_op_data.output_multiplier;
  quant_params->shift = data.reference_op_data.output_shift;

  input_dims->n = data.batches;
  input_dims->h = 1;
  input_dims->w = 1;
  input_dims->c = data.accum_depth;

  filter_dims->n = data.accum_depth;
  filter_dims->h = 1;
  filter_dims->w = 1;
  filter_dims->c = data.output_depth;

  bias_dims->n = 1;
  bias_dims->h = 1;
  bias_dims->w = 1;
  bias_dims->c = data.output_depth;

  output_dims->n = data.batches;
  output_dims->h = 1;
  output_dims->w = 1;
  output_dims->c = data.output_depth;

  ctx->buf = nullptr;
  ctx->size = 0;
  if (data.buffer_idx > -1) {
    ctx->buf = context->GetScratchBuffer(context, data.buffer_idx);
  }
}

AnetRuntimeStatus EvalQuantizedInt4(AnetRuntimeContext* context, AnetRuntimeNode* node,
                               const OpData& data,
                               const AnetRuntimeEvalTensor* input,
                               const AnetRuntimeEvalTensor* filter,
                               const AnetRuntimeEvalTensor* bias,
                               AnetRuntimeEvalTensor* output) {
  const RuntimeShape output_shape = anet_runtime::micro::GetTensorShape(output);

  cmsis_nn_per_tensor_quant_params quant_params;
  cmsis_nn_dims input_dims;
  cmsis_nn_dims filter_dims;
  cmsis_nn_dims bias_dims;
  cmsis_nn_dims output_dims;
  cmsis_nn_context ctx;

  PopulateCommonParams(context, &quant_params, &input_dims, &filter_dims,
                       &bias_dims, &output_dims, &ctx, data);

  const int32_t* bias_data =
      anet_runtime::micro::GetOptionalTensorData<int32_t>(bias);

  cmsis_nn_fc_params fc_params;
  fc_params.input_offset = -data.reference_op_data.input_zero_point;
  fc_params.output_offset = data.reference_op_data.output_zero_point;
  fc_params.filter_offset = 0;
  fc_params.activation.min = data.reference_op_data.output_activation_min;
  fc_params.activation.max = data.reference_op_data.output_activation_max;

  ANET_RUNTIME_ENSURE_EQ(
      context,
      arm_fully_connected_s4(
          &ctx, &fc_params, &quant_params, &input_dims,
          anet_runtime::micro::GetTensorData<int8_t>(input), &filter_dims,
          anet_runtime::micro::GetTensorData<int8_t>(filter), &bias_dims, bias_data,
          &output_dims, anet_runtime::micro::GetTensorData<int8_t>(output)),
      ARM_CMSIS_NN_SUCCESS);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalQuantizedInt8(AnetRuntimeContext* context, AnetRuntimeNode* node,
                               const OpData& data,
                               const AnetRuntimeEvalTensor* input,
                               const AnetRuntimeEvalTensor* filter,
                               const AnetRuntimeEvalTensor* bias,
                               AnetRuntimeEvalTensor* output) {
  const RuntimeShape output_shape = anet_runtime::micro::GetTensorShape(output);
  const int output_dim_count = output_shape.DimensionsCount();

  cmsis_nn_per_tensor_quant_params per_tensor_quant_params;
  cmsis_nn_dims input_dims;
  cmsis_nn_dims filter_dims;
  cmsis_nn_dims bias_dims;
  cmsis_nn_dims output_dims;
  cmsis_nn_context ctx;

  PopulateCommonParams(context, &per_tensor_quant_params, &input_dims,
                       &filter_dims, &bias_dims, &output_dims, &ctx, data);

  const int32_t* bias_data =
      anet_runtime::micro::GetOptionalTensorData<int32_t>(bias);

  if (output_dim_count > 2 && data.accum_depth % 4 == 0) {
    cmsis_nn_conv_params conv_params;
    conv_params.dilation.h = 1;
    conv_params.dilation.w = 1;
    conv_params.input_offset = -data.reference_op_data.input_zero_point;
    conv_params.output_offset = data.reference_op_data.output_zero_point;
    conv_params.stride.h = 1;
    conv_params.stride.w = 1;
    conv_params.padding.h = 0;
    conv_params.padding.w = 0;
    conv_params.activation.min = data.reference_op_data.output_activation_min;
    conv_params.activation.max = data.reference_op_data.output_activation_max;

    cmsis_nn_per_channel_quant_params per_channel_quant_params;
    if (data.reference_op_data.is_per_channel) {
      per_channel_quant_params.multiplier =
          data.reference_op_data.per_channel_output_multiplier;
      per_channel_quant_params.shift =
          data.reference_op_data.per_channel_output_shift;
    } else {
      ANET_RUNTIME_DCHECK_GE(data.buffer_conv_1x1_idx, 4);
      per_channel_quant_params.multiplier = static_cast<int32_t*>(
          context->GetScratchBuffer(context, data.buffer_conv_1x1_idx));
      per_channel_quant_params.shift =
          per_channel_quant_params.multiplier + data.output_depth;

      for (int i = 0; i < data.output_depth; i++) {
        per_channel_quant_params.multiplier[i] =
            per_tensor_quant_params.multiplier;
        per_channel_quant_params.shift[i] = per_tensor_quant_params.shift;
      }
    }

    ANET_RUNTIME_ENSURE_EQ(
        context,
        arm_convolve_1x1_s8_fast(
            &ctx, &conv_params, &per_channel_quant_params, &input_dims,
            anet_runtime::micro::GetTensorData<int8_t>(input), &filter_dims,
            anet_runtime::micro::GetTensorData<int8_t>(filter), &bias_dims, bias_data,
            &output_dims, anet_runtime::micro::GetTensorData<int8_t>(output)),
        ARM_CMSIS_NN_SUCCESS);
  } else {
    cmsis_nn_fc_params fc_params;
    fc_params.input_offset = -data.reference_op_data.input_zero_point;
    fc_params.filter_offset = -data.reference_op_data.filter_zero_point;
    fc_params.output_offset = data.reference_op_data.output_zero_point;
    fc_params.activation.min = data.reference_op_data.output_activation_min;
    fc_params.activation.max = data.reference_op_data.output_activation_max;

    cmsis_nn_quant_params quant_params;
    quant_params.is_per_channel = data.reference_op_data.is_per_channel;

    if (quant_params.is_per_channel) {
      quant_params.multiplier =
          data.reference_op_data.per_channel_output_multiplier;
      quant_params.shift = data.reference_op_data.per_channel_output_shift;
    } else {
      quant_params.multiplier = &per_tensor_quant_params.multiplier;
      quant_params.shift = &per_tensor_quant_params.shift;
    }

    if (data.kernel_sums != nullptr) {
      ctx.buf = data.kernel_sums;
    } else if (ctx.buf != nullptr) {
      // If behaving like batch matmul we calculate kernel sums in eval.
      arm_vector_sum_s8(
          static_cast<int32_t*>(ctx.buf), filter_dims.n, data.output_depth,
          anet_runtime::micro::GetTensorData<int8_t>(filter), fc_params.input_offset,
          fc_params.filter_offset, bias_data);
    }

    ANET_RUNTIME_ENSURE_EQ(
        context,
        arm_fully_connected_wrapper_s8(
            &ctx, &fc_params, &quant_params, &input_dims,
            anet_runtime::micro::GetTensorData<int8_t>(input), &filter_dims,
            anet_runtime::micro::GetTensorData<int8_t>(filter), &bias_dims, bias_data,
            &output_dims, anet_runtime::micro::GetTensorData<int8_t>(output)),
        ARM_CMSIS_NN_SUCCESS);
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalQuantizedInt16(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                const OpData& data,
                                const AnetRuntimeEvalTensor* input,
                                const AnetRuntimeEvalTensor* filter,
                                const AnetRuntimeEvalTensor* bias,
                                AnetRuntimeEvalTensor* output) {
  cmsis_nn_per_tensor_quant_params quant_params;
  cmsis_nn_dims input_dims;
  cmsis_nn_dims filter_dims;
  cmsis_nn_dims bias_dims;
  cmsis_nn_dims output_dims;
  cmsis_nn_context ctx;

  PopulateCommonParams(context, &quant_params, &input_dims, &filter_dims,
                       &bias_dims, &output_dims, &ctx, data);

  const int64_t* bias_data =
      anet_runtime::micro::GetOptionalTensorData<int64_t>(bias);

  cmsis_nn_fc_params fc_params;
  fc_params.input_offset = -data.reference_op_data.input_zero_point;
  fc_params.output_offset = data.reference_op_data.output_zero_point;
  fc_params.filter_offset = 0;
  fc_params.activation.min = data.reference_op_data.output_activation_min;
  fc_params.activation.max = data.reference_op_data.output_activation_max;

  ANET_RUNTIME_ENSURE_EQ(
      context,
      arm_fully_connected_s16(
          &ctx, &fc_params, &quant_params, &input_dims,
          anet_runtime::micro::GetTensorData<int16_t>(input), &filter_dims,
          anet_runtime::micro::GetTensorData<int8_t>(filter), &bias_dims, bias_data,
          &output_dims, anet_runtime::micro::GetTensorData<int16_t>(output)),
      ARM_CMSIS_NN_SUCCESS);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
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
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  // Checks in Prepare ensure input, output and filter types are all the same.
  switch (input->type) {
    case kAnetRuntimeFloat32: {
      const float* bias_data =
          anet_runtime::micro::GetOptionalTensorData<float>(bias);
      anet_runtime::micro::reference_ops::FullyConnected(
          FullyConnectedParamsFloat(params->activation),
          anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(filter),
          anet_runtime::micro::GetTensorData<float>(filter),
          anet_runtime::micro::GetTensorShape(bias), bias_data,
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output));
      break;
    }
    case kAnetRuntimeInt8: {
      switch (filter->type) {
        case kAnetRuntimeInt4:
          return EvalQuantizedInt4(context, node, data, input, filter, bias,
                                   output);
        case kAnetRuntimeInt8:
          return EvalQuantizedInt8(context, node, data, input, filter, bias,
                                   output);
        default:
          MicroPrintf("Filter Type %s (%d) not supported.",
                      AnetRuntimeTypeGetName(filter->type), filter->type);
          return kAnetRuntimeError;
      }
      break;
    }
    case kAnetRuntimeInt16: {
      return EvalQuantizedInt16(context, node, data, input, filter, bias,
                                output);
    }
    default: {
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalInt4(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  // Checks in Prepare ensure input, output and filter types are all the same.
  if (input->type != kAnetRuntimeInt8 && filter->type != kAnetRuntimeInt4) {
    MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                input->type);
    return kAnetRuntimeError;
  }

  return EvalQuantizedInt4(context, node, data, input, filter, bias, output);
}

// Note that the current function names are not ideal at all (this EvalInt8
// function internally calls EvalQuantizedInt8, and there is similar name
// aliasing in the Eval function too). We will be attempting to have a more
// descriptive naming convention but holding off on that for now, since the
// renaming might be coupled with reducing code duplication and some additional
// refactoring.
AnetRuntimeStatus EvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  // Checks in Prepare ensure input, output and filter types are all the same.
  if (input->type != kAnetRuntimeInt8) {
    MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                input->type);
    return kAnetRuntimeError;
  }

  return EvalQuantizedInt8(context, node, data, input, filter, bias, output);
}

AnetRuntimeStatus EvalInt16(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  // Checks in Prepare ensure input, output and filter types are all the same.
  if (input->type != kAnetRuntimeInt16) {
    MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                input->type);
    return kAnetRuntimeError;
  }

  return EvalQuantizedInt16(context, node, data, input, filter, bias, output);
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);
}

ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_INT4() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, EvalInt4);
}

ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_INT8() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, EvalInt8);
}

ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_INT16() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, EvalInt16);
}

}  // namespace micro
}  // namespace anet_runtime
