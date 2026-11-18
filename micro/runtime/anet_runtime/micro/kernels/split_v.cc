#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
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
  const AnetRuntimeIntArray* input_dims = input->dims;
  const AnetRuntimeEvalTensor* output0 =
      anet_runtime::micro::GetEvalOutput(context, node, 0);

  const int split_dimensions = input_dims->size;

  ANET_RUNTIME_DCHECK_LT(axis_value, split_dimensions);
  ANET_RUNTIME_DCHECK_EQ(output0->dims->size, split_dimensions);

  int64_t split_size = 0;
  const int output_count = NumOutputs(node);
  for (int i = 0; i < output_count; i++) {
    split_size +=
        anet_runtime::micro::GetEvalOutput(context, node, i)->dims->data[axis_value];
  }
  ANET_RUNTIME_DCHECK_EQ(split_size, input_dims->data[axis_value]);
  int64_t outer_size = 1;
  for (int i = 0; i < axis_value; ++i) {
    outer_size *= input_dims->data[i];
  }

  int64_t base_inner_size = 1;
  for (int i = axis_value + 1; i < split_dimensions; ++i) {
    base_inner_size *= input_dims->data[i];
  }

  const T* input_ptr = anet_runtime::micro::GetTensorData<T>(input);
  for (int k = 0; k < outer_size; ++k) {
    for (int i = 0; i < output_count; ++i) {
      AnetRuntimeEvalTensor* output_tensor =
          anet_runtime::micro::GetEvalOutput(context, node, i);
      T* output_data = anet_runtime::micro::GetTensorData<T>(output_tensor);
      const int copy_size =
          output_tensor->dims->data[axis_value] * base_inner_size;
      T* output_ptr = output_data + k * copy_size;
      for (int j = 0; j < copy_size; ++j) output_ptr[j] = input_ptr[j];
      input_ptr += copy_size;
    }
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus SplitVPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 3);

  MicroContext* micro_context = GetMicroContext(context);
  // Dynamic output tensors are needed if axis tensor is not constant.
  // But Micro doesn't support dynamic memory allocation, so we only support
  // constant axis tensor for now.
  AnetRuntimeTensor* axis = micro_context->AllocateTempInputTensor(node, 2);
  ANET_RUNTIME_ENSURE_MSG(context, IsConstantTensor(axis),
                     "Non-constant >axis< tensor is not supported");
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus SplitVEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input = anet_runtime::micro::GetEvalInput(context, node, 0);
  const AnetRuntimeEvalTensor* axis = anet_runtime::micro::GetEvalInput(context, node, 2);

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

ANET_MICRO_RUNTIMERegistration Register_SPLIT_V() {
  return anet_runtime::micro::RegisterOp(nullptr, SplitVPrepare, SplitVEval);
}

}  // namespace micro
}  // namespace anet_runtime
