#include "anet_runtime/micro/kernels/internal/reference/integer_ops/l2normalization.h"
#include "anet_runtime/micro/kernels/internal/reference/l2normalization.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

// This file has two implementation of L2Norm.
enum KernelType {
  kReference,
  kGenericOptimized,
};

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus L2NormPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  auto* params = reinterpret_cast<AnetRuntimeL2NormParams*>(node->builtin_data);
  L2NormalizationParams* data =
      static_cast<L2NormalizationParams*>(node->user_data);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) <= 4);

  ANET_RUNTIME_ENSURE(context,
                 output->type == kAnetRuntimeFloat32 || output->type == kAnetRuntimeInt8);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) >= 1);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckElementwiseOutputShape(context, input, output));
  // Evaluation walks rows of the innermost dimension through both tensors.
  ANET_RUNTIME_ENSURE(context, NumDimensions(output) >= 1);
  ANET_RUNTIME_ENSURE_EQ(context,
                         SizeOfDimension(input, NumDimensions(input) - 1),
                         SizeOfDimension(output, NumDimensions(output) - 1));

  if (output->type == kAnetRuntimeInt8) {
    data->input_zero_point = input->params.zero_point;
  } else if (output->type == kAnetRuntimeFloat32) {
    data->input_zero_point = 0;
  }

  // Our implementations don't currently support activations.
  ANET_RUNTIME_ENSURE_EQ(context, params->activation, kAnetRuntimeActNone);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

void* L2NormInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context,
                                           sizeof(L2NormalizationParams));
}

AnetRuntimeStatus L2NormEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const L2NormalizationParams& data =
      *(static_cast<const L2NormalizationParams*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  // TODO(b/143912164): instead of hardcode the epsilon here, we should read it
  // from anet_framework, i.e., adding a params.
  // We don't compute epsilon for quantized kernel:
  //
  // epsilon_float = (epsilon_quant - zp) * scale
  // so
  // espsilon_quant = epsilon_float / scale + zp
  // We know epsilon_float is just a very small number to avoid division by
  // zero error, and scale is > 1, so the integer value of epsilon for quant
  // is just dominated by the zero point.
  // Also, GetInvSqrtQuantizedMultiplierExp handles the scenario where the sum
  // of input value squared is zero case well.
  // So we don't even need to do handle the epsilon for quantized kernel case.
  const float epsilon = 1e-6f;
  if (output->type == kAnetRuntimeFloat32) {
    reference_ops::L2Normalization(data, anet_runtime::micro::GetTensorShape(input),
                                   anet_runtime::micro::GetTensorData<float>(input),
                                   anet_runtime::micro::GetTensorShape(output),
                                   anet_runtime::micro::GetTensorData<float>(output),
                                   epsilon);
  } else if (output->type == kAnetRuntimeInt8) {
    const auto input_shape = anet_runtime::micro::GetTensorShape(input);
    const auto output_shape = anet_runtime::micro::GetTensorShape(output);
    const int trailing_dim = input_shape.DimensionsCount() - 1;
    const int depth =
        MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);
    const int outer_size =
        MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
    reference_integer_ops::L2Normalization(
        data.input_zero_point, outer_size, depth,
        anet_runtime::micro::GetTensorData<int8_t>(input),
        anet_runtime::micro::GetTensorData<int8_t>(output));
  } else {
    MicroPrintf("Output type is %s, requires float.",
                AnetRuntimeTypeGetName(output->type));
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_L2NORM_REF() {
  return anet_runtime::micro::RegisterOp(L2NormInit, L2NormPrepare, L2NormEval);
}

ANET_MICRO_RUNTIMERegistration Register_L2_NORMALIZATION() { return Register_L2NORM_REF(); }

}  // namespace micro
}  // namespace anet_runtime
