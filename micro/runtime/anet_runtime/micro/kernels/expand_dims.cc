#include <cstdint>

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kAxisTensor = 1;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus GetAxisValueFromTensor(AnetRuntimeContext* context,
                                    const AnetRuntimeTensor* axis,
                                    int32_t* axis_value) {
  const int axis_dims = (anet_runtime::micro::GetTensorShape(axis)).DimensionsCount();
  if (axis_dims > 1) {
    MicroPrintf("Axis has only one element for Expand_Dims.", axis_dims);
    return kAnetRuntimeError;
  }

  if (kAnetRuntimeInt32 == (axis->type)) {
    const int32_t* axis_ptr = anet_runtime::micro::GetTensorData<int32_t>(axis);
    *axis_value = axis_ptr[0];
    return kAnetRuntimeOk;
  } else {
    MicroPrintf("Axis type %s (%d) not supported by Expand_Dims.",
                AnetRuntimeTypeGetName(axis->type), axis->type);
    return kAnetRuntimeError;
  }
}

// Verifies that the output tensor's dimension shape is equivalent to inserting
// a dimension of length 1 at the dimension index axis of input's shape as
// defined in removed-link
AnetRuntimeStatus VerifyTensorDim(AnetRuntimeContext* context, const AnetRuntimeTensor* input,
                             const AnetRuntimeTensor* axis_tensor,
                             const AnetRuntimeTensor* output) {
  int32_t axis_value = 0;
  ANET_RUNTIME_ENSURE_OK(context,
                    GetAxisValueFromTensor(context, axis_tensor, &axis_value));

  anet_runtime::micro::RuntimeShape input_shape =
      anet_runtime::micro::GetTensorShape(input);
  if (axis_value < 0) {
    axis_value = input_shape.DimensionsCount() + 1 + axis_value;
  }
  ANET_RUNTIME_ENSURE(
      context, axis_value >= 0 && axis_value <= input_shape.DimensionsCount());

  // ANET_MICRO_RUNTIME only supports fixed dimension tensor and assumes that the output shape
  // is fully specified in the model. As such, ANET_MICRO_RUNTIME directly use the pointer to
  // the dimension array in the model buffer.
  anet_runtime::micro::RuntimeShape output_shape =
      anet_runtime::micro::GetTensorShape(output);

  ANET_RUNTIME_ENSURE(context, output_shape.DimensionsCount() ==
                              input_shape.DimensionsCount() + 1);
  for (int i = 0; i < output_shape.DimensionsCount(); ++i) {
    if (i < axis_value) {
      ANET_RUNTIME_ENSURE(context, output_shape.Dims(i) == input_shape.Dims(i));
    } else if (i == axis_value) {
      ANET_RUNTIME_ENSURE(context, output_shape.Dims(i) == 1);
    } else {
      ANET_RUNTIME_ENSURE(context, output_shape.Dims(i) == input_shape.Dims(i - 1));
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ExpandDimsPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* axis =
      micro_context->AllocateTempInputTensor(node, kAxisTensor);
  ANET_RUNTIME_ENSURE(context, axis != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE(context, NumElements(axis) >= 1);
  ANET_RUNTIME_ENSURE_MSG(context, IsConstantTensor(axis),
                     "Non-constant >axis< tensor is not supported");
  ANET_RUNTIME_ENSURE_OK(context, VerifyTensorDim(context, input, axis, output));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

template <typename T>
void memCopyN(T* out, const T* in, const int num_elements) {
  for (int i = 0; i < num_elements; ++i) {
    out[i] = in[i];
  }
}

AnetRuntimeStatus ExpandDimsEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  const int flat_size = ElementCount(*input->dims);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      memCopyN(anet_runtime::micro::GetTensorData<float>(output),
               anet_runtime::micro::GetTensorData<float>(input), flat_size);
    } break;
    case kAnetRuntimeInt16: {
      memCopyN(anet_runtime::micro::GetTensorData<int16_t>(output),
               anet_runtime::micro::GetTensorData<int16_t>(input), flat_size);
    } break;
    case kAnetRuntimeInt8: {
      memCopyN(anet_runtime::micro::GetTensorData<int8_t>(output),
               anet_runtime::micro::GetTensorData<int8_t>(input), flat_size);
    } break;
    default:
      MicroPrintf(
          "Expand_Dims only currently supports int8, int16 and float32, got "
          "%d.",
          input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_EXPAND_DIMS() {
  return anet_runtime::micro::RegisterOp(nullptr, ExpandDimsPrepare, ExpandDimsEval);
}

}  // namespace micro
}  // namespace anet_runtime
