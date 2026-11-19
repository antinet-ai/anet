#include "anet_runtime/micro/kernels/internal/reference/reverse.h"

#include <stdint.h>

#include <cstdlib>
#include <cstring>

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/kernels/internal/memory_copy.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kMaxDimensions = RuntimeShape::kMaxSmallSize;
constexpr int kInputTensor = 0;
constexpr int kAxisTensor = 1;
constexpr int kOutputTensor = 0;

int comp(const void* a, const void* b) {
  const int* int_a = static_cast<const int*>(a);
  const int* int_b = static_cast<const int*>(b);

  return (*int_a - *int_b);
}

AnetRuntimeStatus ReverseV2Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  // Ensure inputs and outputs exist.
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* axis =
      micro_context->AllocateTempInputTensor(node, kAxisTensor);
  ANET_RUNTIME_ENSURE(context, axis != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(axis), 1);
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) <= kMaxDimensions);
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) >= NumElements(axis));

  if (input->type != kAnetRuntimeInt32 && input->type != kAnetRuntimeFloat32 &&
      input->type != kAnetRuntimeUInt8 && input->type != kAnetRuntimeInt8 &&
      input->type != kAnetRuntimeInt16 && input->type != kAnetRuntimeInt64 &&
      input->type != kAnetRuntimeBool) {
    MicroPrintf("Type '%s' is not supported by reverse.",
                AnetRuntimeTypeGetName(input->type));
    return kAnetRuntimeError;
  }

  if (axis->type != kAnetRuntimeInt32) {
    MicroPrintf("Axis Type '%s' is not supported by reverse.",
                AnetRuntimeTypeGetName(axis->type));
    return kAnetRuntimeError;
  }
  // The value type and output type must match.
  ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckElementwiseOutputShape(context, input, output));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ReverseV2Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* axis =
      micro::GetEvalInput(context, node, kAxisTensor);
  AnetRuntimeEvalTensor* output = micro::GetEvalOutput(context, node, kOutputTensor);

  const int num_axes = static_cast<int>(ElementCount(*axis->dims));

  // Antinet runtime reverse implementation is expecting fixed size 8,
  // so using 8 below.
  std::array<int32_t, 8> axes_data;
  anet_runtime::micro::CopyBytes(axes_data.data(), axis->data.data, sizeof(int32_t) * num_axes);
  const int rank = anet_runtime::micro::GetTensorShape(input).DimensionsCount();
  for (int i = 0; i < num_axes; ++i) {
    if (axes_data[i] < 0) {
      axes_data[i] += rank;
    }
    if (axes_data[i] < 0 || axes_data[i] >= rank) {
      return kAnetRuntimeError;
    }
  }
  std::qsort(axes_data.data(), num_axes, sizeof(int32_t), comp);

  bool is_contiguous = true;
  for (int i = 1; i < num_axes; ++i) {
    if (axes_data[i - 1] + 1 != axes_data[i]) {
      is_contiguous = false;
      break;
    }
  }
  if (!is_contiguous) {
    MicroPrintf("Non-contiguous `axes` not supported");
    return kAnetRuntimeError;
  }

  switch (output->type) {
    case kAnetRuntimeFloat32:
      reference_ops::Reverse<float>(
          axes_data, num_axes, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorData<float>(output));
      break;
    case kAnetRuntimeInt32:
      reference_ops::Reverse<int32_t>(
          axes_data, num_axes, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int32_t>(input),
          anet_runtime::micro::GetTensorData<int32_t>(output));
      break;
    case kAnetRuntimeInt16:
      reference_ops::Reverse<int16_t>(
          axes_data, num_axes, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int16_t>(input),
          anet_runtime::micro::GetTensorData<int16_t>(output));
      break;
    case kAnetRuntimeInt8:
    case kAnetRuntimeUInt8:
      reference_ops::Reverse<uint8_t>(
          axes_data, num_axes, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<uint8_t>(input),
          anet_runtime::micro::GetTensorData<uint8_t>(output));
      break;
    case kAnetRuntimeInt64:
      reference_ops::Reverse<int64_t>(
          axes_data, num_axes, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int64_t>(input),
          anet_runtime::micro::GetTensorData<int64_t>(output));
      break;
    case kAnetRuntimeBool:
      reference_ops::Reverse<bool>(axes_data, num_axes,
                                   anet_runtime::micro::GetTensorShape(input),
                                   anet_runtime::micro::GetTensorData<bool>(input),
                                   anet_runtime::micro::GetTensorData<bool>(output));
      break;
    default:
      MicroPrintf("Output type '%s' (%d) is not supported.",
                  AnetRuntimeTypeGetName(output->type), output->type);
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_REVERSE_V2() {
  return anet_runtime::micro::RegisterOp(nullptr, ReverseV2Prepare, ReverseV2Eval);
}

}  // namespace micro
}  // namespace anet_runtime
