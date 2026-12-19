#include "anet_runtime/micro/kernels/internal/reference/resize_nearest_neighbor.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kSizeTensor = 1;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus ResizeNearestNeighborPrepare(AnetRuntimeContext* context,
                                          AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  AnetRuntimeTensor* size =
      micro_context->AllocateTempInputTensor(node, kSizeTensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);

  // Our current implementations rely on the input being 4D,
  // and the size being 1D tensor with exactly 2 elements.
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, size != nullptr);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, input->type);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 4);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(size), 1);
  ANET_RUNTIME_ENSURE_EQ(context, size->type, kAnetRuntimeInt32);
  ANET_RUNTIME_ENSURE_EQ(context, size->dims->data[0], 2);

  ANET_RUNTIME_ENSURE_MSG(context, IsConstantTensor(size),
                     "Non-constant >size< tensor is not supported");
  // Evaluation takes the output height and width from the size tensor and
  // writes them into the output with the input's batch and depth.
  ANET_RUNTIME_ENSURE_EQ(context, NumElements(size), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 4);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(output, 0),
                         SizeOfDimension(input, 0));
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(output, 1),
                         GetTensorData<int32_t>(size)[0]);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(output, 2),
                         GetTensorData<int32_t>(size)[1]);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(output, 3),
                         SizeOfDimension(input, 3));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(size);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus ResizeNearestNeighborEval(AnetRuntimeContext* context,
                                       AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<AnetRuntimeResizeNearestNeighborParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* size =
      anet_runtime::micro::GetEvalInput(context, node, kSizeTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  anet_runtime::micro::ResizeNearestNeighborParams op_params;
  op_params.align_corners = params->align_corners;
  op_params.half_pixel_centers = params->half_pixel_centers;

  if (output->type == kAnetRuntimeFloat32) {
    reference_ops::ResizeNearestNeighbor(
        op_params, anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int32_t>(input),
        anet_runtime::micro::GetTensorShape(size),
        anet_runtime::micro::GetTensorData<int32_t>(size),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int32_t>(output));
  } else if (output->type == kAnetRuntimeInt8) {
    reference_ops::ResizeNearestNeighbor(
        op_params, anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int8_t>(input),
        anet_runtime::micro::GetTensorShape(size),
        anet_runtime::micro::GetTensorData<int32_t>(size),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int8_t>(output));
  } else if (output->type == kAnetRuntimeInt16) {
    reference_ops::ResizeNearestNeighbor(
        op_params, anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int16_t>(input),
        anet_runtime::micro::GetTensorShape(size),
        anet_runtime::micro::GetTensorData<int32_t>(size),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int16_t>(output));
  } else {
    MicroPrintf("Output tensor type %s (%d) not supported.",
                AnetRuntimeTypeGetName(output->type), output->type);

    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_RESIZE_NEAREST_NEIGHBOR() {
  return anet_runtime::micro::RegisterOp(nullptr, ResizeNearestNeighborPrepare,
                                   ResizeNearestNeighborEval);
}

}  // namespace micro
}  // namespace anet_runtime
