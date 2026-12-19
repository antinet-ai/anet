#include "anet_runtime/micro/kernels/internal/reference/pooling.h"

#include "arm_nnfunctions.h"
#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/pooling.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

struct OpData {
  OpDataPooling reference_op_data;

  // Index to buffer for optimizations if applicable.
  int buffer_idx;
};

void PopulateCommonParams(
    AnetRuntimeContext* const context, cmsis_nn_dims* const input_dims,
    cmsis_nn_dims* const output_dims, cmsis_nn_pool_params* const pool_params,
    cmsis_nn_context* const ctx, cmsis_nn_dims* const filter_dims,
    const OpData& data, const RuntimeShape& input_shape,
    const RuntimeShape& output_shape, const AnetRuntimePoolParams* params) {
  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int depth = MatchingDim(input_shape, 3, output_shape, 3);

  input_dims->n = batches;
  input_dims->h = input_shape.Dims(1);
  input_dims->w = input_shape.Dims(2);
  input_dims->c = depth;

  output_dims->n = batches;
  output_dims->h = output_shape.Dims(1);
  output_dims->w = output_shape.Dims(2);
  output_dims->c = depth;

  pool_params->stride.h = params->stride_height;
  pool_params->stride.w = params->stride_width;
  pool_params->padding.h = data.reference_op_data.padding.height;
  pool_params->padding.w = data.reference_op_data.padding.width;
  pool_params->activation.min = data.reference_op_data.activation_min;
  pool_params->activation.max = data.reference_op_data.activation_max;

  filter_dims->n = 1;
  filter_dims->h = params->filter_height;
  filter_dims->w = params->filter_width;
  filter_dims->c = 1;
  ctx->buf = nullptr;
  ctx->size = 0;
  if (data.buffer_idx > -1) {
    ctx->buf = context->GetScratchBuffer(context, data.buffer_idx);
  }
}

void AverageEvalQuantized(AnetRuntimeContext* context, const AnetRuntimeNode* node,
                          const AnetRuntimePoolParams* params, const OpData& data,
                          const AnetRuntimeEvalTensor* input,
                          AnetRuntimeEvalTensor* output) {
  ANET_RUNTIME_DCHECK((input->type == kAnetRuntimeInt8) || (input->type == kAnetRuntimeInt16));

  RuntimeShape input_shape = micro::GetTensorShape(input);
  ANET_RUNTIME_DCHECK_EQ(input_shape.DimensionsCount(), 4);

  RuntimeShape output_shape = micro::GetTensorShape(output);
  ANET_RUNTIME_DCHECK_EQ(output_shape.DimensionsCount(), 4);

  cmsis_nn_dims input_dims;
  cmsis_nn_dims output_dims;
  cmsis_nn_pool_params pool_params;
  cmsis_nn_dims filter_dims;
  cmsis_nn_context ctx;

  PopulateCommonParams(context, &input_dims, &output_dims, &pool_params, &ctx,
                       &filter_dims, data, input_shape, output_shape, params);

  if (input->type == kAnetRuntimeInt8) {
    ANET_RUNTIME_DCHECK_EQ(
        arm_avgpool_s8(&ctx, &pool_params, &input_dims,
                       micro::GetTensorData<int8_t>(input), &filter_dims,
                       &output_dims, micro::GetTensorData<int8_t>(output)),
        ARM_CMSIS_NN_SUCCESS);
  } else {
    ANET_RUNTIME_DCHECK_EQ(
        arm_avgpool_s16(&ctx, &pool_params, &input_dims,
                        micro::GetTensorData<int16_t>(input), &filter_dims,
                        &output_dims, micro::GetTensorData<int16_t>(output)),
        ARM_CMSIS_NN_SUCCESS);
  }
}

AnetRuntimeStatus MaxEvalQuantized(AnetRuntimeContext* context, const AnetRuntimeNode* node,
                              const AnetRuntimePoolParams* params,
                              const OpData& data, const AnetRuntimeEvalTensor* input,
                              AnetRuntimeEvalTensor* output) {
  ANET_RUNTIME_DCHECK((input->type == kAnetRuntimeInt8) || (input->type == kAnetRuntimeInt16));

  RuntimeShape input_shape = micro::GetTensorShape(input);
  ANET_RUNTIME_DCHECK_EQ(input_shape.DimensionsCount(), 4);

  RuntimeShape output_shape = micro::GetTensorShape(output);
  ANET_RUNTIME_DCHECK_EQ(output_shape.DimensionsCount(), 4);

  cmsis_nn_dims input_dims;
  cmsis_nn_dims output_dims;
  cmsis_nn_pool_params pool_params;
  cmsis_nn_dims filter_dims;
  cmsis_nn_context ctx;

  PopulateCommonParams(context, &input_dims, &output_dims, &pool_params, &ctx,
                       &filter_dims, data, input_shape, output_shape, params);

  if (input->type == kAnetRuntimeInt8) {
    ANET_RUNTIME_DCHECK_EQ(
        arm_max_pool_s8(&ctx, &pool_params, &input_dims,
                        micro::GetTensorData<int8_t>(input), &filter_dims,
                        &output_dims, micro::GetTensorData<int8_t>(output)),
        ARM_CMSIS_NN_SUCCESS);
  } else {
    ANET_RUNTIME_DCHECK_EQ(
        arm_max_pool_s16(&ctx, &pool_params, &input_dims,
                         micro::GetTensorData<int16_t>(input), &filter_dims,
                         &output_dims, micro::GetTensorData<int16_t>(output)),
        ARM_CMSIS_NN_SUCCESS);
  }

  return kAnetRuntimeOk;
}

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus MaxPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_STATUS(PoolingPrepare(context, node));
  // Set buffer index to a reset value
  static_cast<OpData*>(node->user_data)->buffer_idx = -1;
  return kAnetRuntimeOk;
}

AnetRuntimeStatus AveragePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_STATUS(PoolingPrepare(context, node));

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kPoolingInputTensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kPoolingOutputTensor);

  if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) {
    RuntimeShape input_shape = GetTensorShape(input);
    ANET_RUNTIME_DCHECK_EQ(input_shape.DimensionsCount(), 4);

    RuntimeShape output_shape = GetTensorShape(output);
    ANET_RUNTIME_DCHECK_EQ(output_shape.DimensionsCount(), 4);

    const int depth = MatchingDim(input_shape, 3, output_shape, 3);
    const int output_width = output_shape.Dims(2);

    const int32_t buffer_size =
        input->type == kAnetRuntimeInt16
            ? arm_avgpool_s16_get_buffer_size(output_width, depth)
            : arm_avgpool_s8_get_buffer_size(output_width, depth);

    auto* data = static_cast<OpData*>(node->user_data);
    if (buffer_size > 0) {
      ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
          context, buffer_size, &data->buffer_idx));
    } else {
      data->buffer_idx = -1;
    }
  }

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus AverageEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  // Inputs and outputs share the same type, guaranteed by the converter.
  if (input->type == kAnetRuntimeFloat32) {
    AveragePoolingEvalFloat(context, node, params, &data.reference_op_data,
                            input, output);
  } else if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) {
    AverageEvalQuantized(context, node, params, data, input, output);
  } else {
    MicroPrintf("Input type %s is not currently supported",
                AnetRuntimeTypeGetName(input->type));
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus AverageEvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  ANET_RUNTIME_DCHECK(input->type == kAnetRuntimeInt8);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  AverageEvalQuantized(context, node, params, data, input, output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus AverageEvalInt16(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  ANET_RUNTIME_DCHECK(input->type == kAnetRuntimeInt16);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  AverageEvalQuantized(context, node, params, data, input, output);

  return kAnetRuntimeOk;
}
AnetRuntimeStatus MaxEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  if (input->type == kAnetRuntimeFloat32) {
    MaxPoolingEvalFloat(context, node, params, &data.reference_op_data, input,
                        output);
  } else if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) {
    MaxEvalQuantized(context, node, params, data, input, output);
  } else {
    MicroPrintf("Input type %s is not currently supported",
                AnetRuntimeTypeGetName(input->type));
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus MaxEvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  ANET_RUNTIME_DCHECK(input->type == kAnetRuntimeInt8);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  MaxEvalQuantized(context, node, params, data, input, output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MaxEvalInt16(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  ANET_RUNTIME_DCHECK(input->type == kAnetRuntimeInt16);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  MaxEvalQuantized(context, node, params, data, input, output);
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_AVERAGE_POOL_2D_INT8() {
  return anet_runtime::micro::RegisterOp(Init, AveragePrepare, AverageEvalInt8);
}

ANET_MICRO_RUNTIMERegistration Register_AVERAGE_POOL_2D_INT16() {
  return anet_runtime::micro::RegisterOp(Init, AveragePrepare, AverageEvalInt16);
}

ANET_MICRO_RUNTIMERegistration Register_AVERAGE_POOL_2D() {
  return anet_runtime::micro::RegisterOp(Init, AveragePrepare, AverageEval);
}

ANET_MICRO_RUNTIMERegistration Register_MAX_POOL_2D_INT8() {
  return anet_runtime::micro::RegisterOp(Init, MaxPrepare, MaxEvalInt8);
}

ANET_MICRO_RUNTIMERegistration Register_MAX_POOL_2D_INT16() {
  return anet_runtime::micro::RegisterOp(Init, MaxPrepare, MaxEvalInt16);
}

ANET_MICRO_RUNTIMERegistration Register_MAX_POOL_2D() {
  return anet_runtime::micro::RegisterOp(Init, MaxPrepare, MaxEval);
}

}  // namespace micro
}  // namespace anet_runtime
