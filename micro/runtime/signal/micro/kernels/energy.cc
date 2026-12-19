#include "signal/src/energy.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_context.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

// Indices into the init flexbuffer's vector.
// The parameter's name is in the comment that follows.
// Elements in the vectors are ordered alphabetically by parameter name.
constexpr int kEndIndexIndex = 0;    // 'end_index'
constexpr int kStartIndexIndex = 1;  // 'start_index'

struct ANET_MICRO_RUNTIMESignalEnergyParams {
  int32_t end_index;
  int32_t start_index;
};

void* EnergyInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  auto* data =
      static_cast<ANET_MICRO_RUNTIMESignalEnergyParams*>(context->AllocatePersistentBuffer(
          context, sizeof(ANET_MICRO_RUNTIMESignalEnergyParams)));

  if (data == nullptr) {
    return nullptr;
  }

  if (!anet_runtime::FlexbufferHoldsVectorOf(
          reinterpret_cast<const uint8_t*>(buffer), length,
          kStartIndexIndex + 1)) {
    return nullptr;
  }
  anet_runtime::FlexbufferWrapper fbw(reinterpret_cast<const uint8_t*>(buffer),
                                length);
  data->end_index = fbw.ElementAsInt32(kEndIndexIndex);
  data->start_index = fbw.ElementAsInt32(kStartIndexIndex);
  return data;
}

AnetRuntimeStatus EnergyPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 1);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeUInt32);
  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
  // The input holds one complex (real, imaginary) pair per output element.
  ANET_RUNTIME_ENSURE(context, NumElements(input) >= 2 * NumElements(output));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EnergyEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<ANET_MICRO_RUNTIMESignalEnergyParams*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  const Complex<int16_t>* input_data =
      anet_runtime::micro::GetTensorData<Complex<int16_t>>(input);
  uint32_t* output_data = anet_runtime::micro::GetTensorData<uint32_t>(output);

  anet_micro_runtime_signal::SpectrumToEnergy(input_data, params->start_index,
                                params->end_index, output->dims->data[0],
                                output_data);
  return kAnetRuntimeOk;
}

}  // namespace

namespace anet_micro_runtime_signal {
ANET_MICRO_RUNTIMERegistration* Register_ENERGY() {
  static ANET_MICRO_RUNTIMERegistration r =
      anet_runtime::micro::RegisterOp(EnergyInit, EnergyPrepare, EnergyEval);
  return &r;
}
}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_ENERGY;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
