#include <algorithm>
#include <type_traits>

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus CastPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckElementwiseOutputShape(context, input, output));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

template <typename ToT, typename FromT>
ToT CastValue(FromT a) {
  if constexpr (std::is_floating_point_v<FromT> && std::is_integral_v<ToT> &&
                !std::is_same_v<ToT, bool>) {
    return anet_runtime::SafeCast<ToT>(a);
  } else {
    return static_cast<ToT>(a);
  }
}

template <typename FromT, typename ToT>
void copyCast(const FromT* in, ToT* out, int num_elements) {
  std::transform(in, in + num_elements, out,
                 [](FromT a) { return CastValue<ToT>(a); });
}

template <typename FromT>
AnetRuntimeStatus copyToTensor(AnetRuntimeContext* context, const FromT* in,
                          AnetRuntimeEvalTensor* out, int num_elements) {
  switch (out->type) {
    case kAnetRuntimeInt8:
      copyCast(in, out->data.int8, num_elements);
      break;
    case kAnetRuntimeInt16:
      copyCast(in, out->data.i16, num_elements);
      break;
    case kAnetRuntimeInt32:
      copyCast(in, out->data.i32, num_elements);
      break;
    case kAnetRuntimeUInt32:
      copyCast(in, out->data.u32, num_elements);
      break;
    case kAnetRuntimeFloat32:
      copyCast(in, anet_runtime::micro::GetTensorData<float>(out), num_elements);
      break;
    case kAnetRuntimeBool:
      copyCast(in, anet_runtime::micro::GetTensorData<bool>(out), num_elements);
      break;
    default:
      // Unsupported type.
      MicroPrintf("Output type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(out->type), out->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CastEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  int num_elements = MatchingFlatSize(anet_runtime::micro::GetTensorShape(input),
                                      anet_runtime::micro::GetTensorShape(output));

  switch (input->type) {
    case kAnetRuntimeInt8:
      return copyToTensor(context, input->data.int8, output, num_elements);
    case kAnetRuntimeInt16:
      return copyToTensor(context, anet_runtime::micro::GetTensorData<int16_t>(input),
                          output, num_elements);
    case kAnetRuntimeInt32:
      return copyToTensor(context, anet_runtime::micro::GetTensorData<int32_t>(input),
                          output, num_elements);
    case kAnetRuntimeUInt32:
      return copyToTensor(context,
                          anet_runtime::micro::GetTensorData<uint32_t>(input), output,
                          num_elements);
    case kAnetRuntimeFloat32:
      return copyToTensor(context, anet_runtime::micro::GetTensorData<float>(input),
                          output, num_elements);
    case kAnetRuntimeBool:
      return copyToTensor(context, anet_runtime::micro::GetTensorData<bool>(input),
                          output, num_elements);
    default:
      // Unsupported type.
      MicroPrintf("Input type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(input->type), input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_CAST() {
  return anet_runtime::micro::RegisterOp(nullptr, CastPrepare, CastEval);
}

}  // namespace micro
}  // namespace anet_runtime
