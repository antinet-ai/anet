#include "anet_runtime/micro/kernels/internal/reference/space_to_batch_nd.h"

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kBlockShapeTensor = 1;
constexpr int kCropsTensor = 2;
constexpr int kOutputTensor = 0;

// Currently, only 3D NHC and 4D NHWC input/output op_context are supported.
// In case of 3D input, it will be extended to 3D NHWC by adding W=1.
// The 4D array need to have exactly 2 spatial dimensions.
// TODO(b/149952582): Support arbitrary dimension in SpaceToBatchND.
const int kInputOutputMinDimensionNum = 3;
const int kInputOutputMaxDimensionNum = 4;

void* SpaceToBatchNDInit(AnetRuntimeContext* context, const char* buffer,
                         size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(SpaceToBatchParams));
}

AnetRuntimeStatus SpaceToBatchNDPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 3);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr && output != nullptr);

  ANET_RUNTIME_ENSURE(context, NumDimensions(input) >= kInputOutputMinDimensionNum);
  ANET_RUNTIME_ENSURE(context, NumDimensions(output) >= kInputOutputMinDimensionNum);
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) <= kInputOutputMaxDimensionNum);
  ANET_RUNTIME_ENSURE(context, NumDimensions(output) <= kInputOutputMaxDimensionNum);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  AnetRuntimeTensor* block_shape =
      micro_context->AllocateTempInputTensor(node, kBlockShapeTensor);
  ANET_RUNTIME_ENSURE(context, block_shape != nullptr);
  AnetRuntimeTensor* paddings =
      micro_context->AllocateTempInputTensor(node, kCropsTensor);
  ANET_RUNTIME_ENSURE(context, paddings != nullptr);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckSpaceBatchShapes(context, input, output, block_shape, paddings));
  micro_context->DeallocateTempAnetRuntimeTensor(block_shape);
  micro_context->DeallocateTempAnetRuntimeTensor(paddings);

  // Padded elements are filled with real zero, which is the output zero point
  // for quantized types.
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  auto* params = static_cast<SpaceToBatchParams*>(node->user_data);
  params->output_offset =
      input->type == kAnetRuntimeInt8 ? output->params.zero_point : 0;

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus SpaceToBatchNDEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const SpaceToBatchParams& params =
      *(static_cast<const SpaceToBatchParams*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* block_shape =
      anet_runtime::micro::GetEvalInput(context, node, kBlockShapeTensor);
  const AnetRuntimeEvalTensor* crops =
      anet_runtime::micro::GetEvalInput(context, node, kCropsTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  switch (input->type) {  // Already know in/out types are same.
    case kAnetRuntimeFloat32:
      reference_ops::SpaceToBatchND(
          params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(block_shape),
          anet_runtime::micro::GetTensorData<int32_t>(block_shape),
          anet_runtime::micro::GetTensorShape(crops),
          anet_runtime::micro::GetTensorData<int32_t>(crops),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output));
      break;
    case kAnetRuntimeInt8:
      reference_ops::SpaceToBatchND(
          params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int8_t>(input),
          anet_runtime::micro::GetTensorShape(block_shape),
          anet_runtime::micro::GetTensorData<int32_t>(block_shape),
          anet_runtime::micro::GetTensorShape(crops),
          anet_runtime::micro::GetTensorData<int32_t>(crops),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int8_t>(output));
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace.

ANET_MICRO_RUNTIMERegistration Register_SPACE_TO_BATCH_ND() {
  return anet_runtime::micro::RegisterOp(SpaceToBatchNDInit, SpaceToBatchNDPrepare,
                                   SpaceToBatchNDEval);
}

}  // namespace micro
}  // namespace anet_runtime
