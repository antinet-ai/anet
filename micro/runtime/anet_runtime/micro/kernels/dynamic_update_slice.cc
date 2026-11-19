#include "anet_runtime/micro/kernels/dynamic_update_slice.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/kernels/internal/memory_copy.h"

namespace anet_runtime {
namespace micro {
constexpr int kMaxDimensions = RuntimeShape::kMaxSmallSize;

namespace {

void CalculateClampedStartIndices(int num_dims, const int64_t* raw_indices_data,
                                  const int32_t* input_dims_data,
                                  const int32_t* update_dims_data,
                                  int32_t* clamped_start_indices_output) {
  for (int i = 0; i < num_dims; ++i) {
    clamped_start_indices_output[i] = static_cast<int32_t>(std::clamp<int64_t>(
        raw_indices_data[i], 0, input_dims_data[i] - update_dims_data[i]));
  }
  return;
}

// Recursive helper for N-dimensional slice update.
template <typename T>
void UpdateSliceRecursive(int current_dim, int max_dims,
                          const int32_t* output_strides,
                          const int32_t* update_strides,
                          const int32_t* update_dims_data,
                          const T* update_tensor_data,
                          const int32_t* clamped_start_indices,
                          T* output_tensor_data) {
  if (current_dim == max_dims) return;
  output_tensor_data +=
      clamped_start_indices[current_dim] * output_strides[current_dim];
  if (current_dim == max_dims - 1) {
    anet_runtime::micro::CopyBytes(output_tensor_data, update_tensor_data,
                update_dims_data[max_dims - 1] * sizeof(T));
  } else {
    for (int i = 0; i < update_dims_data[current_dim]; ++i) {
      UpdateSliceRecursive<T>(current_dim + 1, max_dims, output_strides,
                              update_strides, update_dims_data,
                              update_tensor_data, clamped_start_indices,
                              output_tensor_data);
      output_tensor_data += output_strides[current_dim];
      update_tensor_data += update_strides[current_dim];
    }
  }
}

// Main dispatch function for Eval, templated on data type.
template <typename T>
void EvalImpl(const AnetRuntimeEvalTensor* operand_eval,
              const AnetRuntimeEvalTensor* update_eval, const int64_t* indices_eval,
              AnetRuntimeEvalTensor* output_eval) {
  const RuntimeShape operand_shape =
      anet_runtime::micro::GetTensorShape(operand_eval);
  const RuntimeShape update_shape = anet_runtime::micro::GetTensorShape(update_eval);
  const T* update_tensor_data = anet_runtime::micro::GetTensorData<T>(update_eval);
  T* output_tensor_data = anet_runtime::micro::GetTensorData<T>(output_eval);

  const int num_dims = operand_shape.DimensionsCount();
  if (operand_shape.FlatSize() == update_shape.FlatSize()) {
    anet_runtime::micro::CopyBytes(output_tensor_data, update_tensor_data,
                ElementCount(*operand_eval->dims) * sizeof(T));
    return;
  }

  // If the operation is not done in-place, copy the input data to the output.
  if (operand_eval->data.data != output_eval->data.data) {
    anet_runtime::micro::CopyBytes(output_eval->data.data, operand_eval->data.data,
                ElementCount(*operand_eval->dims) * sizeof(T));
  }

  // If update tensor is empty, no actual update is needed after operand copy.
  if (ElementCount(*update_eval->dims) == 0) {
    return;
  }

  // Calculate clamped start indices (stack-allocated)
  int32_t clamped_start_indices[kMaxDimensions];
  CalculateClampedStartIndices(num_dims, indices_eval, operand_shape.DimsData(),
                               update_shape.DimsData(), clamped_start_indices);

  // Calculate strides (stack-allocated)
  int32_t output_stride[kMaxDimensions];
  int32_t update_stride[kMaxDimensions];
  output_stride[num_dims - 1] = 1;
  update_stride[num_dims - 1] = 1;
  for (int i = num_dims - 2; i >= 0; --i) {
    output_stride[i] = output_stride[i + 1] * operand_shape.Dims(i + 1);
    update_stride[i] = update_stride[i + 1] * update_shape.Dims(i + 1);
  }

  // Perform the N-dimensional update
  // The recursive function needs base pointers and initial offsets.
  UpdateSliceRecursive<T>(
      /*current_dim=*/0, num_dims, output_stride, update_stride,
      update_shape.DimsData(), update_tensor_data, clamped_start_indices,
      output_tensor_data);
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 3);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  // Use MicroContext to allocate temporary tensors for inspection
  // This is a robust pattern shown in EMBEDDING_LOOKUP.
  AnetRuntimeTensor* operand = micro_context->AllocateTempInputTensor(
      node, kDynamicUpdateSliceOperandTensor);
  ANET_RUNTIME_ENSURE(context, operand != nullptr);

  AnetRuntimeTensor* update = micro_context->AllocateTempInputTensor(
      node, kDynamicUpdateSliceUpdateTensor);
  ANET_RUNTIME_ENSURE(context, update != nullptr);

  AnetRuntimeTensor* start_indices = micro_context->AllocateTempInputTensor(
      node, kDynamicUpdateSliceStartIndicesTensor);
  ANET_RUNTIME_ENSURE(context, start_indices != nullptr);

  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(
      node, kDynamicUpdateSliceOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  // Type checks
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, operand->type, update->type);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, operand->type);
  // Evaluation copies the operand into the output and updates it in place.
  ANET_RUNTIME_ENSURE(context, HaveSameShapes(output, operand));
  ANET_RUNTIME_ENSURE(context, start_indices->type == kAnetRuntimeInt32 ||
                              start_indices->type == kAnetRuntimeInt64);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(start_indices), 1);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(start_indices, 0),
                    NumDimensions(operand));
  ANET_RUNTIME_ENSURE(context, NumDimensions(operand) >= 1 &&
                              NumDimensions(operand) <= kMaxDimensions);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(update), NumDimensions(operand));
  // Check that update dimensions are not larger than operand dimensions
  for (int i = 0; i < NumDimensions(operand); ++i) {
    ANET_RUNTIME_ENSURE(context,
                   SizeOfDimension(update, i) <= SizeOfDimension(operand, i));
  }

  // Deallocate temporary tensors
  micro_context->DeallocateTempAnetRuntimeTensor(operand);
  micro_context->DeallocateTempAnetRuntimeTensor(update);
  micro_context->DeallocateTempAnetRuntimeTensor(start_indices);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* operand_eval = anet_runtime::micro::GetEvalInput(
      context, node, kDynamicUpdateSliceOperandTensor);
  const AnetRuntimeEvalTensor* update_eval = anet_runtime::micro::GetEvalInput(
      context, node, kDynamicUpdateSliceUpdateTensor);
  const AnetRuntimeEvalTensor* indices_eval = anet_runtime::micro::GetEvalInput(
      context, node, kDynamicUpdateSliceStartIndicesTensor);
  AnetRuntimeEvalTensor* output_eval = anet_runtime::micro::GetEvalOutput(
      context, node, kDynamicUpdateSliceOutputTensor);

  const auto& input_shape = anet_runtime::micro::GetTensorShape(operand_eval);
  const int input_dims = input_shape.DimensionsCount();
  int64_t indices_data_i64[kMaxDimensions];
  if (indices_eval->type == kAnetRuntimeInt32) {
    for (int i = 0; i < input_dims; i++)
      indices_data_i64[i] = static_cast<int64_t>(indices_eval->data.i32[i]);
  } else if (indices_eval->type == kAnetRuntimeInt64) {
    for (int i = 0; i < input_dims; i++)
      indices_data_i64[i] = indices_eval->data.i64[i];
  } else {
    ANET_RUNTIME_KERNEL_LOG(context,
                       "DynamicUpdateSlice only currently supports "
                       "int32 or int64 indices type, got %d.",
                       indices_eval->type);
    return kAnetRuntimeError;
  }
  // Dispatch based on tensor type
  switch (operand_eval->type) {
    case kAnetRuntimeFloat32:
      EvalImpl<float>(operand_eval, update_eval, indices_data_i64, output_eval);
      break;
    case kAnetRuntimeInt8:
      EvalImpl<int8_t>(operand_eval, update_eval, indices_data_i64,
                       output_eval);
      break;
    case kAnetRuntimeInt16:
      EvalImpl<int16_t>(operand_eval, update_eval, indices_data_i64,
                        output_eval);
      break;
    case kAnetRuntimeInt32:
      EvalImpl<int32_t>(operand_eval, update_eval, indices_data_i64,
                        output_eval);
      break;
    default:
      MicroPrintf("DYNAMIC_UPDATE_SLICE: Operand type %s not supported.",
                  AnetRuntimeTypeGetName(operand_eval->type));
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_DYNAMIC_UPDATE_SLICE() {
  return anet_runtime::micro::RegisterOp(/*init=*/nullptr, /*prepare=*/Prepare,
                                   /*invoke=*/Eval);
}

}  // namespace micro
}  // namespace anet_runtime
