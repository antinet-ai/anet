#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

template <typename T>
AnetRuntimeStatus SplitImpl(AnetRuntimeContext* context, AnetRuntimeNode* node,
                       const AnetRuntimeEvalTensor* input, int axis_value) {
  const int output_count = NumOutputs(node);
  const AnetRuntimeIntArray* input_dims = input->dims;
  const AnetRuntimeEvalTensor* output0 =
      anet_runtime::micro::GetEvalOutput(context, node, 0);
  const AnetRuntimeIntArray* output_dims = output0->dims;

  const int split_dimensions = input_dims->size;
  int axis = axis_value < 0 ? axis_value + split_dimensions : axis_value;

  ANET_RUNTIME_DCHECK_LT(axis, split_dimensions);
  ANET_RUNTIME_DCHECK_EQ(output_dims->size, split_dimensions);

  int64_t split_size = output_dims->data[axis] * output_count;

  ANET_RUNTIME_DCHECK_EQ(split_size, input_dims->data[axis]);
  int64_t outer_size = 1;
  for (int i = 0; i < axis; ++i) {
    outer_size *= input_dims->data[i];
  }

  int64_t base_inner_size = 1;
  for (int i = axis + 1; i < split_dimensions; ++i) {
    base_inner_size *= input_dims->data[i];
  }

  const T* input_ptr = anet_runtime::micro::GetTensorData<T>(input);
  for (int k = 0; k < outer_size; ++k) {
    for (int i = 0; i < output_count; ++i) {
      AnetRuntimeEvalTensor* t = anet_runtime::micro::GetEvalOutput(context, node, i);
      T* output_data = anet_runtime::micro::GetTensorData<T>(t);
      const int copy_size = output_dims->data[axis] * base_inner_size;
      T* output_ptr = output_data + k * copy_size;
      for (int j = 0; j < copy_size; ++j) output_ptr[j] = input_ptr[j];
      input_ptr += copy_size;
    }
  }

  return kAnetRuntimeOk;
}

// Evaluation reads the axis from the constant axis tensor and copies
// consecutive slices of the input along it into the outputs, each of the
// input's shape outside the axis; their axis sizes must add up to the input's.
AnetRuntimeStatus CheckSplitOutputs(AnetRuntimeContext* context,
                                    AnetRuntimeNode* node,
                                    const AnetRuntimeTensor* input,
                                    const AnetRuntimeTensor* axis_tensor,
                                    bool outputs_have_equal_size) {
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, axis_tensor->type, kAnetRuntimeInt32);
  ANET_RUNTIME_ENSURE(context, NumElements(axis_tensor) >= 1);
  const int input_rank = NumDimensions(input);
  int axis = GetTensorData<int32_t>(axis_tensor)[0];
  if (axis < 0) {
    axis += input_rank;
  }
  ANET_RUNTIME_ENSURE(context, axis >= 0 && axis < input_rank);
  ANET_RUNTIME_ENSURE(context, NumOutputs(node) >= 1);
  MicroContext* micro_context = GetMicroContext(context);
  int64_t split_axis_size = 0;
  int first_output_axis_size = 0;
  for (int i = 0; i < NumOutputs(node); ++i) {
    AnetRuntimeTensor* output =
        micro_context->AllocateTempOutputTensor(node, i);
    ANET_RUNTIME_ENSURE(context, output != nullptr);
    ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, input->type);
    ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), input_rank);
    for (int dimension = 0; dimension < input_rank; ++dimension) {
      if (dimension != axis) {
        ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(output, dimension),
                               SizeOfDimension(input, dimension));
      }
    }
    if (i == 0) {
      first_output_axis_size = SizeOfDimension(output, axis);
    }
    if (outputs_have_equal_size) {
      ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(output, axis),
                             first_output_axis_size);
    }
    split_axis_size += SizeOfDimension(output, axis);
    micro_context->DeallocateTempAnetRuntimeTensor(output);
  }
  ANET_RUNTIME_ENSURE(context, split_axis_size == SizeOfDimension(input, axis));
  return kAnetRuntimeOk;
}

AnetRuntimeStatus SplitPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* axis = micro_context->AllocateTempInputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, axis != nullptr);

  // Dynamic output tensors are needed if axis tensor is not constant.
  // But Micro doesn't support dynamic memory allocation, so we only support
  // constant axis tensor for now.
  ANET_RUNTIME_ENSURE_MSG(context, IsConstantTensor(axis),
                     "Non-constant >axis< tensor is not supported");
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  AnetRuntimeTensor* input = micro_context->AllocateTempInputTensor(node, 1);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckSplitOutputs(context, node, input, axis,
                        /*outputs_have_equal_size=*/true));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus SplitEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* axis = anet_runtime::micro::GetEvalInput(context, node, 0);
  const AnetRuntimeEvalTensor* input = anet_runtime::micro::GetEvalInput(context, node, 1);

  int axis_value = anet_runtime::micro::GetTensorData<int32_t>(axis)[0];
  if (axis_value < 0) {
    axis_value += input->dims->size;
  }

  if (axis_value < 0 || axis_value >= input->dims->size) {
    return kAnetRuntimeError;
  }

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      return SplitImpl<float>(context, node, input, axis_value);
    }
    case kAnetRuntimeInt8: {
      return SplitImpl<int8_t>(context, node, input, axis_value);
    }
    case kAnetRuntimeInt16: {
      return SplitImpl<int16_t>(context, node, input, axis_value);
    }
    case kAnetRuntimeInt32: {
      return SplitImpl<int32_t>(context, node, input, axis_value);
    }
    default:
      MicroPrintf("Type %s currently not supported.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SPLIT() {
  return anet_runtime::micro::RegisterOp(nullptr, SplitPrepare, SplitEval);
}

}  // namespace micro
}  // namespace anet_runtime
