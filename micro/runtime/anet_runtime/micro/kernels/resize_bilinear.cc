#include "anet_runtime/micro/kernels/internal/reference/resize_bilinear.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kSizeTensor = 1;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus ResizeBilinearPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  AnetRuntimeTensor* size =
      micro_context->AllocateTempInputTensor(node, kSizeTensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);

  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, size != nullptr);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, input->type);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 4);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(size), 1);

  ANET_RUNTIME_ENSURE_EQ(context, size->type, kAnetRuntimeInt32);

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

  // Ensure params are valid.
  auto* params =
      reinterpret_cast<AnetRuntimeResizeBilinearParams*>(node->builtin_data);
  if (params->half_pixel_centers && params->align_corners) {
    MicroPrintf("If half_pixel_centers is True, align_corners must be False.");
    return kAnetRuntimeError;
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(size);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ResizeBilinearEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<AnetRuntimeResizeBilinearParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* size =
      anet_runtime::micro::GetEvalInput(context, node, kSizeTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  if (output->type == kAnetRuntimeFloat32) {
    anet_runtime::micro::ResizeBilinearParams op_params;
    op_params.align_corners = params->align_corners;
    op_params.half_pixel_centers = params->half_pixel_centers;
    reference_ops::ResizeBilinear(op_params,
                                  anet_runtime::micro::GetTensorShape(input),
                                  anet_runtime::micro::GetTensorData<float>(input),
                                  anet_runtime::micro::GetTensorShape(size),
                                  anet_runtime::micro::GetTensorData<int32_t>(size),
                                  anet_runtime::micro::GetTensorShape(output),
                                  anet_runtime::micro::GetTensorData<float>(output));
  } else if (output->type == kAnetRuntimeInt8) {
    anet_runtime::micro::ResizeBilinearParams op_params;
    op_params.align_corners = params->align_corners;
    op_params.half_pixel_centers = params->half_pixel_centers;
    reference_ops::ResizeBilinearInteger(
        op_params, anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int8_t>(input),
        anet_runtime::micro::GetTensorShape(size),
        anet_runtime::micro::GetTensorData<int32_t>(size),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int8_t>(output));
  } else {
    MicroPrintf("Output type is %d, requires float or int8.", output->type);
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_RESIZE_BILINEAR() {
  return anet_runtime::micro::RegisterOp(nullptr, ResizeBilinearPrepare,
                                   ResizeBilinearEval);
}

}  // namespace micro
}  // namespace anet_runtime
