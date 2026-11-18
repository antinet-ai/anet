#include "anet_runtime/micro/kernels/maximum_minimum.h"

#include "arm_nnfunctions.h"
#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

cmsis_nn_dims FillVariableShape(const RuntimeShape& shape) {
  RuntimeShape extended_shape = RuntimeShape::ExtendedShape(4, shape);
  return {extended_shape.Dims(0), extended_shape.Dims(1),
          extended_shape.Dims(2), extended_shape.Dims(3)};
}

AnetRuntimeStatus EvalMaximum(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpContext op_context(context, node);
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kMaximumMinimumInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kMaximumMinimumInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kMaximumMinimumOutputTensor);

  RuntimeShape input_1_shape = anet_runtime::micro::GetTensorShape(input1);
  RuntimeShape input_2_shape = anet_runtime::micro::GetTensorShape(input2);
  RuntimeShape output_shape = anet_runtime::micro::GetTensorShape(output);

  cmsis_nn_dims input_1_dims = FillVariableShape(input_1_shape);
  cmsis_nn_dims input_2_dims = FillVariableShape(input_2_shape);
  cmsis_nn_dims output_dims = FillVariableShape(output_shape);

  switch (op_context.output->type) {
    case kAnetRuntimeInt8:
      cmsis_nn_context ctx;
      ctx.buf = nullptr;
      ctx.size = 0;

      arm_maximum_s8(
          &ctx, anet_runtime::micro::GetTensorData<int8_t>(input1), &input_1_dims,
          anet_runtime::micro::GetTensorData<int8_t>(input2), &input_2_dims,
          anet_runtime::micro::GetTensorData<int8_t>(output), &output_dims);
      break;
    case kAnetRuntimeFloat32:
      AnetRuntimeOperation<float, MaximumOp>(context, node, op_context);
      break;
    case kAnetRuntimeInt16:
      AnetRuntimeOperation<int16_t, MaximumOp>(context, node, op_context);
      break;
    case kAnetRuntimeInt32:
      AnetRuntimeOperation<int32_t, MaximumOp>(context, node, op_context);
      break;
    case kAnetRuntimeInt64:
      AnetRuntimeOperation<int64_t, MaximumOp>(context, node, op_context);
      break;
    default:
      MicroPrintf("Type %s (%d) is not supported by Maximum/Minimum.",
                  AnetRuntimeTypeGetName(op_context.output->type),
                  op_context.output->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalMaximumInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpContext op_context(context, node);
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kMaximumMinimumInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kMaximumMinimumInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kMaximumMinimumOutputTensor);

  RuntimeShape input_1_shape = anet_runtime::micro::GetTensorShape(input1);
  RuntimeShape input_2_shape = anet_runtime::micro::GetTensorShape(input2);
  RuntimeShape output_shape = anet_runtime::micro::GetTensorShape(output);

  cmsis_nn_dims input_1_dims = FillVariableShape(input_1_shape);
  cmsis_nn_dims input_2_dims = FillVariableShape(input_2_shape);
  cmsis_nn_dims output_dims = FillVariableShape(output_shape);

  switch (op_context.output->type) {
    case kAnetRuntimeInt8:
      cmsis_nn_context ctx;
      ctx.buf = nullptr;
      ctx.size = 0;

      arm_maximum_s8(
          &ctx, anet_runtime::micro::GetTensorData<int8_t>(input1), &input_1_dims,
          anet_runtime::micro::GetTensorData<int8_t>(input2), &input_2_dims,
          anet_runtime::micro::GetTensorData<int8_t>(output), &output_dims);
      break;
    default:
      MicroPrintf("Type %s (%d) is not supported by Maximum Int8 Registration.",
                  AnetRuntimeTypeGetName(op_context.output->type),
                  op_context.output->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalMinimum(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpContext op_context(context, node);
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kMaximumMinimumInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kMaximumMinimumInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kMaximumMinimumOutputTensor);

  RuntimeShape input_1_shape = anet_runtime::micro::GetTensorShape(input1);
  RuntimeShape input_2_shape = anet_runtime::micro::GetTensorShape(input2);
  RuntimeShape output_shape = anet_runtime::micro::GetTensorShape(output);

  cmsis_nn_dims input_1_dims = FillVariableShape(input_1_shape);
  cmsis_nn_dims input_2_dims = FillVariableShape(input_2_shape);
  cmsis_nn_dims output_dims = FillVariableShape(output_shape);

  switch (op_context.output->type) {
    case kAnetRuntimeInt8:
      cmsis_nn_context ctx;
      ctx.buf = nullptr;
      ctx.size = 0;

      arm_minimum_s8(
          &ctx, anet_runtime::micro::GetTensorData<int8_t>(input1), &input_1_dims,
          anet_runtime::micro::GetTensorData<int8_t>(input2), &input_2_dims,
          anet_runtime::micro::GetTensorData<int8_t>(output), &output_dims);
      break;
    case kAnetRuntimeFloat32:
      AnetRuntimeOperation<float, MinimumOp>(context, node, op_context);
      break;
    case kAnetRuntimeInt16:
      AnetRuntimeOperation<int16_t, MinimumOp>(context, node, op_context);
      break;
    case kAnetRuntimeInt32:
      AnetRuntimeOperation<int32_t, MinimumOp>(context, node, op_context);
      break;
    case kAnetRuntimeInt64:
      AnetRuntimeOperation<int64_t, MinimumOp>(context, node, op_context);
      break;
    default:
      MicroPrintf("Type %s (%d) is not supported by Maximum/Minimum.",
                  AnetRuntimeTypeGetName(op_context.output->type),
                  op_context.output->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalMinimumInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpContext op_context(context, node);
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kMaximumMinimumInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kMaximumMinimumInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kMaximumMinimumOutputTensor);

  RuntimeShape input_1_shape = anet_runtime::micro::GetTensorShape(input1);
  RuntimeShape input_2_shape = anet_runtime::micro::GetTensorShape(input2);
  RuntimeShape output_shape = anet_runtime::micro::GetTensorShape(output);

  cmsis_nn_dims input_1_dims = FillVariableShape(input_1_shape);
  cmsis_nn_dims input_2_dims = FillVariableShape(input_2_shape);
  cmsis_nn_dims output_dims = FillVariableShape(output_shape);

  switch (op_context.output->type) {
    case kAnetRuntimeInt8:
      cmsis_nn_context ctx;
      ctx.buf = nullptr;
      ctx.size = 0;

      arm_minimum_s8(
          &ctx, anet_runtime::micro::GetTensorData<int8_t>(input1), &input_1_dims,
          anet_runtime::micro::GetTensorData<int8_t>(input2), &input_2_dims,
          anet_runtime::micro::GetTensorData<int8_t>(output), &output_dims);
      break;
    default:
      MicroPrintf("Type %s (%d) is not supported by Minimum Int8 registration.",
                  AnetRuntimeTypeGetName(op_context.output->type),
                  op_context.output->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_MAXIMUM() {
  return anet_runtime::micro::RegisterOp(nullptr, MaximumMinimumPrepare,
                                         EvalMaximum);
}

ANET_MICRO_RUNTIMERegistration Register_MINIMUM() {
  return anet_runtime::micro::RegisterOp(nullptr, MaximumMinimumPrepare,
                                         EvalMinimum);
}

ANET_MICRO_RUNTIMERegistration Register_MAXIMUM_INT8() {
  return anet_runtime::micro::RegisterOp(nullptr, MaximumMinimumPrepare,
                                         EvalMaximumInt8);
}

ANET_MICRO_RUNTIMERegistration Register_MINIMUM_INT8() {
  return anet_runtime::micro::RegisterOp(nullptr, MaximumMinimumPrepare,
                                         EvalMinimumInt8);
}

}  // namespace micro
}  // namespace anet_runtime
