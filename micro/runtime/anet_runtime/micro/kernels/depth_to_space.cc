#include "anet_runtime/micro/kernels/internal/reference/depth_to_space.h"

#include <stdint.h>

#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

// input/output tensor shape rank associations
constexpr int kBatchRank = 0;
constexpr int kHeightRank = 1;
constexpr int kWidthRank = 2;
constexpr int kDepthRank = 3;

AnetRuntimeStatus CalculateOpData(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<AnetRuntimeDepthToSpaceParams*>(node->builtin_data);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 4);

  auto data_type = output->type;
  ANET_RUNTIME_ENSURE(context,
                 data_type == kAnetRuntimeFloat32 || data_type == kAnetRuntimeInt8);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);

  const int block_size = params->block_size;
  ANET_RUNTIME_ENSURE(context, block_size > 0);
  const int input_height = input->dims->data[kHeightRank];
  const int input_width = input->dims->data[kWidthRank];
  const int input_channels = input->dims->data[kDepthRank];
  int output_height = input_height * block_size;
  int output_width = input_width * block_size;
  int output_channels = input_channels / block_size / block_size;

  ANET_RUNTIME_ENSURE_EQ(context, input_height, output_height / block_size);
  ANET_RUNTIME_ENSURE_EQ(context, input_width, output_width / block_size);
  ANET_RUNTIME_ENSURE_EQ(context, input_channels,
                    output_channels * block_size * block_size);

  // We must update the output tensor dimensions.
  // The dims storage is expected to be the same area in memory
  // for both AnetRuntimeTensor and AnetRuntimeEvalTensor.  This is important
  // because AnetRuntimeTensor in the MicroInterpreter is a temporary
  // allocation.  For the KernelRunner interpreter, AnetRuntimeEvalTensor
  // is a temporary allocation.  We must therefore relocate the dims
  // from the FlatBuffer to the persistent storage arena.
  const int computed_dims[] = {input->dims->data[kBatchRank], output_height,
                               output_width, output_channels};
  ANET_RUNTIME_ENSURE_STATUS(
      CheckComputedOutputShape(context, output, 4, computed_dims));
  AnetRuntimeEvalTensor* output_eval =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  ANET_RUNTIME_ENSURE_OK(context, anet_runtime::micro::CreateWritableTensorDimsWithCopy(
                                 context, output, output_eval));
  output->dims->data[kBatchRank] = input->dims->data[kBatchRank];
  output->dims->data[kHeightRank] = output_height;
  output->dims->data[kWidthRank] = output_width;
  output->dims->data[kDepthRank] = output_channels;

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus DepthToSpacePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return CalculateOpData(context, node);
}

AnetRuntimeStatus DepthToSpaceEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params =
      reinterpret_cast<AnetRuntimeDepthToSpaceParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  anet_runtime::micro::DepthToSpaceParams op_params;
  op_params.block_size = static_cast<int32_t>(params->block_size);

  switch (input->type) {  // Already know in/out types are same.
    case kAnetRuntimeFloat32:
      reference_ops::DepthToSpace(op_params,
                                  anet_runtime::micro::GetTensorShape(input),
                                  anet_runtime::micro::GetTensorData<float>(input),
                                  anet_runtime::micro::GetTensorShape(output),
                                  anet_runtime::micro::GetTensorData<float>(output));
      break;
    case kAnetRuntimeInt8:
      reference_ops::DepthToSpace(op_params,
                                  anet_runtime::micro::GetTensorShape(input),
                                  anet_runtime::micro::GetTensorData<int8_t>(input),
                                  anet_runtime::micro::GetTensorShape(output),
                                  anet_runtime::micro::GetTensorData<int8_t>(output));
      break;
    default:
      MicroPrintf("DEPTH_TO_SPACE only supports FLOAT32 and INT8, got %s.",
                  AnetRuntimeTypeGetName(output->type));
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_DEPTH_TO_SPACE() {
  return anet_runtime::micro::RegisterOp(nullptr, DepthToSpacePrepare,
                                   DepthToSpaceEval);
}

}  // namespace micro
}  // namespace anet_runtime
