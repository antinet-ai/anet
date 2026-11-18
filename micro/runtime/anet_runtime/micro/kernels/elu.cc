#include "anet_runtime/micro/kernels/internal/reference/elu.h"

#include <algorithm>
#include <limits>

#include "anet_runtime/micro/kernels/internal/cppmath.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

// Input/output tensor index.
constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

// OLD-TODO(b/142762739): We should figure out a multi-threading plan for most
// of the activation ops below.

struct OpData {
  int8_t table[256];
};

using TransformFunc = float (*)(float);

template <typename T>
void PopulateLookupTable(const AnetRuntimeTensor* input, const AnetRuntimeTensor* output,
                         const TransformFunc transform, OpData* data) {
  if (sizeof(T) != 1) {
    MicroPrintf("Lookup table valid only for 8bit");
    ANET_RUNTIME_ABORT;
  }

  const float inverse_scale = 1 / output->params.scale;
  int32_t maxval = std::numeric_limits<T>::max();
  int32_t minval = std::numeric_limits<T>::min();
  for (int32_t val = minval; val <= maxval; ++val) {
    const float dequantized =
        input->params.scale * (val - input->params.zero_point);
    const float transformed = transform(dequantized);
    const float rescaled = AnetRuntimeRound(transformed * inverse_scale);
    const int32_t quantized =
        static_cast<int32_t>(rescaled + output->params.zero_point);
    data->table[static_cast<uint8_t>(static_cast<T>(val))] =
        static_cast<T>(std::clamp(quantized, minval, maxval));
  }
}

// OLD-TODO(b/143696793): move this to optimized_ops.
void EvalUsingLookupTable(const OpData* data, const AnetRuntimeEvalTensor* input,
                          AnetRuntimeEvalTensor* output) {
  const int size = MatchingFlatSize(anet_runtime::micro::GetTensorShape(input),
                                    anet_runtime::micro::GetTensorShape(output));
  int8_t* output_data = anet_runtime::micro::GetTensorData<int8_t>(output);
  const int8_t* input_data = anet_runtime::micro::GetTensorData<int8_t>(input);

  for (int i = 0; i < size; ++i) {
    output_data[i] = data->table[static_cast<uint8_t>(input_data[i])];
  }
}

AnetRuntimeStatus CalculateOpData(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckElementwiseOutputShape(context, input, output));

  // Use LUT to handle quantized elu path.
  if (input->type == kAnetRuntimeInt8) {
    OpData* data = static_cast<OpData*>(node->user_data);
    TransformFunc transform = [](float value) {
      return value < 0.0f ? std::exp(value) - 1.0f : value;
    };
    PopulateLookupTable<int8_t>(input, output, transform, data);
  }
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

void* EluInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  // This is a builtin op, so we don't use the contents in 'buffer', if any.
  // Instead, we allocate a new object to carry information from Prepare() to
  // Eval().
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus EluPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return CalculateOpData(context, node);
}

AnetRuntimeStatus EluEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  switch (input->type) {
    case kAnetRuntimeFloat32: {
      reference_ops::Elu(anet_runtime::micro::GetTensorShape(input),
                         anet_runtime::micro::GetTensorData<float>(input),
                         anet_runtime::micro::GetTensorShape(output),
                         anet_runtime::micro::GetTensorData<float>(output));
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt8: {
      const OpData* data = static_cast<OpData*>(node->user_data);
      EvalUsingLookupTable(data, input, output);
      return kAnetRuntimeOk;
    }
    default:
      MicroPrintf("ELU only supports float32 and int8 currently, got %s.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
  }
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_ELU() {
  return anet_runtime::micro::RegisterOp(EluInit, EluPrepare, EluEval);
}

}  // namespace micro
}  // namespace anet_runtime
