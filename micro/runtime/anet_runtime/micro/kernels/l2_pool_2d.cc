#include <stddef.h>
#include <stdint.h>

#include "anet_runtime/micro/kernels/internal/reference/pooling.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

// Input/output tensor index.
constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

// required rank for input/output tensor shape
constexpr int kTensorShapeRank = 4;

// input/output tensor shape rank associations
enum { kBatchRank = 0, kHeightRank, kWidthRank, kChannelRank };

AnetRuntimeStatus L2Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  auto* params = static_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), kTensorShapeRank);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), kTensorShapeRank);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);

  int batches = SizeOfDimension(input, kBatchRank);
  int height = SizeOfDimension(input, kHeightRank);
  int width = SizeOfDimension(input, kWidthRank);
  int channels_out = SizeOfDimension(input, kChannelRank);

  // Matching GetWindowedOutputSize in reference framework.
  auto padding = params->padding;
  int out_width, out_height;

  ANET_RUNTIME_ENSURE_STATUS(ComputePaddingHeightWidthChecked(
      params->stride_height, params->stride_width, 1, 1, height, width,
      params->filter_height, params->filter_width, padding, &out_height,
      &out_width, &params->computed.padding));

  // We currently don't have a quantized implementation of L2Pool
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeFloat32);
  const int computed_dims[] = {batches, out_height, out_width, channels_out};
  ANET_RUNTIME_ENSURE_STATUS(
      CheckComputedOutputShape(context, output, 4, computed_dims));

  // We must update the output tensor dimensions.
  // The dims storage is expected to be the same area in memory
  // for both AnetRuntimeTensor and AnetRuntimeEvalTensor.  This is important
  // because AnetRuntimeTensor in the MicroInterpreter is a temporary
  // allocation.  For the KernelRunner interpreter, AnetRuntimeEvalTensor
  // is a temporary allocation.  We must therefore relocate the dims
  // from the FlatBuffer to the persistent storage arena.
  AnetRuntimeEvalTensor* output_eval =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  ANET_RUNTIME_ENSURE_OK(context, anet_runtime::micro::CreateWritableTensorDimsWithCopy(
                                 context, output, output_eval));
  output->dims->data[kBatchRank] = batches;
  output->dims->data[kHeightRank] = out_height;
  output->dims->data[kWidthRank] = out_width;
  output->dims->data[kChannelRank] = channels_out;

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input);

  return kAnetRuntimeOk;
}

void L2EvalFloat(const AnetRuntimePoolParams& params, const AnetRuntimeEvalTensor& input,
                 anet_runtime::micro::PoolParams* op_params,
                 AnetRuntimeEvalTensor* output) {
  float activation_min, activation_max;
  CalculateActivationRange(params.activation, &activation_min, &activation_max);

  op_params->float_activation_min = activation_min;
  op_params->float_activation_max = activation_max;
  reference_ops::L2Pool(*op_params, anet_runtime::micro::GetTensorShape(&input),
                        anet_runtime::micro::GetTensorData<float>(&input),
                        anet_runtime::micro::GetTensorShape(output),
                        anet_runtime::micro::GetTensorData<float>(output));
}

AnetRuntimeStatus L2Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = static_cast<const AnetRuntimePoolParams*>(node->builtin_data);

  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);

  anet_runtime::micro::PoolParams op_params;
  op_params.stride_height = params->stride_height;
  op_params.stride_width = params->stride_width;
  op_params.filter_height = params->filter_height;
  op_params.filter_width = params->filter_width;
  op_params.padding_values.height = params->computed.padding.height;
  op_params.padding_values.width = params->computed.padding.width;

  switch (input->type) {  // Already know in/out types are same.
    case kAnetRuntimeFloat32:
      L2EvalFloat(*params, *input, &op_params, output);
      break;
    default:
      MicroPrintf("L2_POOL_2D only supports float32 currently, got %s.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_L2_POOL_2D() {
  return anet_runtime::micro::RegisterOp(nullptr, L2Prepare, L2Eval);
}

}  // namespace micro
}  // namespace anet_runtime
