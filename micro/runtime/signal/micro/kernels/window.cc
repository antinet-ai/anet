#include "signal/src/window.h"

#include <stdint.h>

#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kWeightsTensor = 1;
constexpr int kOutputTensor = 0;

// Indices into the init flexbuffer's vector.
// The parameter's name is in the comment that follows.
// Elements in the vectors are ordered alphabetically by parameter name.
constexpr int kShiftIndex = 0;  // 'shift'

struct ANET_MICRO_RUNTIMESignalWindowParams {
  int32_t shift;
  int32_t input_size;
};

void* WindowInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  const uint8_t* buffer_t = reinterpret_cast<const uint8_t*>(buffer);

  auto* params =
      static_cast<ANET_MICRO_RUNTIMESignalWindowParams*>(context->AllocatePersistentBuffer(
          context, sizeof(ANET_MICRO_RUNTIMESignalWindowParams)));
  if (params == nullptr || !anet_runtime::FlexbufferHoldsVectorOf(
                               buffer_t, length, kShiftIndex + 1)) {
    return nullptr;
  }

  anet_runtime::FlexbufferWrapper fbw(buffer_t, length);
  params->shift = fbw.ElementAsInt32(kShiftIndex);
  return params;
}

AnetRuntimeStatus WindowPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* weights =
      micro_context->AllocateTempInputTensor(node, kWeightsTensor);
  ANET_RUNTIME_ENSURE(context, weights != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE(context, NumDimensions(input) >= 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(weights), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), NumDimensions(output));

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, weights->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE(context, NumElements(input) == NumElements(output));

  auto* params = reinterpret_cast<ANET_MICRO_RUNTIMESignalWindowParams*>(node->user_data);
  ANET_RUNTIME_ENSURE(context, params != nullptr);
  // ApplyWindow shifts an int32_t product right by this amount.
  ANET_RUNTIME_ENSURE(context, params->shift >= 0 && params->shift < 32);
  RuntimeShape input_shape = GetTensorShape(input);
  params->input_size = input_shape.FlatSize();
  // The evaluation applies the window to whole consecutive runs of the input.
  const int weight_size = SizeOfDimension(weights, 0);
  ANET_RUNTIME_ENSURE(context, weight_size > 0);
  ANET_RUNTIME_ENSURE_EQ(context, params->input_size % weight_size, 0);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(weights);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus WindowEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<ANET_MICRO_RUNTIMESignalWindowParams*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* weights =
      anet_runtime::micro::GetEvalInput(context, node, kWeightsTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  const int16_t* input_data = anet_runtime::micro::GetTensorData<int16_t>(input);
  const int16_t* weight_data = anet_runtime::micro::GetTensorData<int16_t>(weights);
  int16_t* output_data = anet_runtime::micro::GetTensorData<int16_t>(output);
  int weight_size = weights->dims->data[0];

  for (int i = 0; i < params->input_size; i += weight_size) {
    ::anet_micro_runtime_signal::ApplyWindow(&input_data[i], weight_data, weight_size,
                               params->shift, &output_data[i]);
  }
  return kAnetRuntimeOk;
}
}  // namespace

// TODO(b/286250473): remove namespace once de-duped libraries
namespace anet_micro_runtime_signal {

ANET_MICRO_RUNTIMERegistration* Register_WINDOW() {
  static ANET_MICRO_RUNTIMERegistration r =
      anet_runtime::micro::RegisterOp(WindowInit, WindowPrepare, WindowEval);
  return &r;
}

}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_WINDOW;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
