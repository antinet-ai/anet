#include "anet_runtime/micro/kernels/internal/reference/broadcast_to.h"

#include <stdint.h>

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"

namespace anet_runtime {
namespace micro {
namespace {
constexpr int kInputTensor = 0;
constexpr int kShapeTensor = 1;
constexpr int kOutputTensor = 0;
// Support a maximum of 5 dimensions in ANET_MICRO_RUNTIME.
constexpr int kMaxDims = 5;

AnetRuntimeStatus ValidateOutputTensor(AnetRuntimeContext* context, AnetRuntimeTensor* input,
                                  AnetRuntimeTensor* shape, AnetRuntimeTensor* output) {
  // Ensures the shape is 1D tensor.
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(shape), 1);

  // Ensure output dims is not less than input dims.
  int input_num_dims = NumDimensions(input);
  int output_num_dims = NumDimensions(output);
  int shape_num_dims = SizeOfDimension(shape, 0);
  ANET_RUNTIME_ENSURE_MSG(context, output_num_dims == shape_num_dims,
                     "Output must match with the expected shape dimension.");
  ANET_RUNTIME_ENSURE_MSG(context, input_num_dims <= output_num_dims,
                     "Output shape must be broadcastable from input shape.");
  ANET_RUNTIME_ENSURE_MSG(context, output_num_dims <= kMaxDims,
                     "BroadcastTo only supports 1-5D tensor.");

  // Check if output shape is broadcastable from input shape.
  auto get_shape_data = [shape](int i) -> int32_t {
    if (shape->type == kAnetRuntimeInt32) {
      return GetTensorData<int32_t>(shape)[i];
    } else {
      return GetTensorData<int64_t>(shape)[i];
    }
  };

  int extending_dims = output_num_dims - input_num_dims;
  for (int idx = 0; idx < input_num_dims; ++idx) {
    ANET_RUNTIME_ENSURE_MSG(
        context,
        (SizeOfDimension(input, idx) == 1 ||
         SizeOfDimension(input, idx) == get_shape_data(extending_dims + idx)),
        "Output shape must be broadcastable from input shape.");
  }

  // Validating the shape of the output tensor.
  anet_runtime::micro::RuntimeShape output_shape =
      anet_runtime::micro::GetTensorShape(output);
  for (int idx = 0; idx < output_num_dims; ++idx) {
    ANET_RUNTIME_ENSURE(context, output_shape.Dims(idx) == get_shape_data(idx));
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus BroadcastToPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE(context, NumInputs(node) == 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  AnetRuntimeTensor* shape =
      micro_context->AllocateTempInputTensor(node, kShapeTensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, shape != nullptr);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_MSG(context, (NumDimensions(input) <= kMaxDims),
                     "BroadcastTo only supports 1-5D tensor.");

  ANET_RUNTIME_ENSURE(context,
                 shape->type == kAnetRuntimeInt32 || shape->type == kAnetRuntimeInt64);
  ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);

  // Does not support String type due to its variable size. This limitation is
  // the same as Antinet runtime.
  ANET_RUNTIME_ENSURE(context, input->type != kAnetRuntimeString);

  ANET_RUNTIME_ENSURE_MSG(context, IsConstantTensor(shape),
                     "Non-constant >shape< tensor is not supported");

  ANET_RUNTIME_ENSURE_STATUS(ValidateOutputTensor(context, input, shape, output));
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(shape);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus BroadcastToEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output = micro::GetEvalOutput(context, node, kOutputTensor);

  // BroadcastTo op support up to 5 dims, different from 8 dims in Antinet runtime.
  reference_ops::BroadcastTo<kMaxDims>(
      micro::GetTensorShape(input), input->data.raw,
      micro::GetTensorShape(output), output->data.raw, input->type);
  return kAnetRuntimeOk;
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_BROADCAST_TO() {
  return anet_runtime::micro::RegisterOp(nullptr, BroadcastToPrepare,
                                   BroadcastToEval);
}

}  // namespace micro
}  // namespace anet_runtime
