#include "anet_runtime/micro/kernels/internal/reference/fill.h"

#include <stdint.h>

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

template <typename T>
AnetRuntimeStatus EnsureEqImpl(AnetRuntimeContext* context, const AnetRuntimeIntArray* array,
                          const AnetRuntimeTensor* tensor) {
  for (int i = 0; i < array->size; ++i) {
    ANET_RUNTIME_ENSURE_EQ(context, array->data[i], GetTensorData<T>(tensor)[i]);
  }
  return kAnetRuntimeOk;
}

// Ensure the equality of an int array and a tensor, which must be
// one-dimensional and of an integer type.
AnetRuntimeStatus EnsureEq(AnetRuntimeContext* context, const AnetRuntimeIntArray* array,
                      const AnetRuntimeTensor* tensor) {
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(tensor), 1);
  const auto tensor_len = tensor->dims->data[0];
  ANET_RUNTIME_ENSURE_EQ(context, array->size, tensor_len);

  switch (tensor->type) {
    case kAnetRuntimeInt8:
      return EnsureEqImpl<int8_t>(context, array, tensor);
    case kAnetRuntimeInt16:
      return EnsureEqImpl<int16_t>(context, array, tensor);
    case kAnetRuntimeInt32:
      return EnsureEqImpl<int32_t>(context, array, tensor);
    case kAnetRuntimeInt64:
      return EnsureEqImpl<int64_t>(context, array, tensor);
    default:
      MicroPrintf("cannot compare int array to tensor of type %d.",
                  tensor->type);
      return kAnetRuntimeError;
  }
}

constexpr int kDimsTensor = 0;
constexpr int kValueTensor = 1;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus FillPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  // Ensure inputs and outputs exist.
  AnetRuntimeTensor* dims =
      micro_context->AllocateTempInputTensor(node, kDimsTensor);
  ANET_RUNTIME_ENSURE(context, dims != nullptr);
  AnetRuntimeTensor* value =
      micro_context->AllocateTempInputTensor(node, kValueTensor);
  ANET_RUNTIME_ENSURE(context, value != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  // The value tensor must be a scalar.
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(value), 0);

  // The value type and output type must match.
  ANET_RUNTIME_ENSURE_EQ(context, value->type, output->type);

  // The dimension of the output tensor is known in model already.
  ANET_RUNTIME_DCHECK(output->dims != nullptr);

  ANET_RUNTIME_ENSURE_MSG(context, IsConstantTensor(dims),
                     "Non-constant >dims< tensor is not supported");
  // The dims tensor must match the output tensor shape.
  // As a byproduct, ensures the dims tensor is of an integer type.
  ANET_RUNTIME_ENSURE_OK(context, EnsureEq(context, output->dims, dims));

  micro_context->DeallocateTempAnetRuntimeTensor(dims);
  micro_context->DeallocateTempAnetRuntimeTensor(value);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

template <typename T>
void FillImpl(const AnetRuntimeEvalTensor* value, AnetRuntimeEvalTensor* output) {
  reference_ops::Fill(
      micro::GetTensorShape(value), micro::GetTensorData<T>(value),
      micro::GetTensorShape(output), micro::GetTensorData<T>(output));
}

AnetRuntimeStatus FillEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* value =
      micro::GetEvalInput(context, node, kValueTensor);
  AnetRuntimeEvalTensor* output = micro::GetEvalOutput(context, node, kOutputTensor);

  switch (value->type) {
    case kAnetRuntimeFloat32:
      FillImpl<float>(value, output);
      break;
    case kAnetRuntimeInt32:
      FillImpl<int32_t>(value, output);
      break;
    case kAnetRuntimeInt8:
      FillImpl<int8_t>(value, output);
      break;
    default:
      MicroPrintf("Fill only currently supports float32 for input 1, got %d.",
                  AnetRuntimeTypeGetName(value->type));
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_FILL() {
  return anet_runtime::micro::RegisterOp(nullptr, FillPrepare, FillEval);
}

}  // namespace micro
}  // namespace anet_runtime
