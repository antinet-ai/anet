#include "anet_runtime/micro/kernels/internal/reference/floor_div.h"

#include "anet_runtime/micro/kernels/internal/reference/binary_function.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

// Input/output tensor index.
constexpr int kInputTensor1 = 0;
constexpr int kInputTensor2 = 1;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus CalculateOpData(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  AnetRuntimeTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kInputTensor1);
  ANET_RUNTIME_ENSURE(context, input1 != nullptr);
  AnetRuntimeTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kInputTensor2);
  ANET_RUNTIME_ENSURE(context, input2 != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input1->type, input2->type);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input1->type, output->type);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckBroadcastOutputShape(context, input1, input2, output));

  micro_context->DeallocateTempAnetRuntimeTensor(input1);
  micro_context->DeallocateTempAnetRuntimeTensor(input2);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

void* FloorDivInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return nullptr;
}

AnetRuntimeStatus FloorDivPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return CalculateOpData(context, node);
}

template <typename T>
AnetRuntimeStatus EvalFloorDiv(AnetRuntimeContext* context,
                          const AnetRuntimeEvalTensor* input1,
                          const AnetRuntimeEvalTensor* input2,
                          AnetRuntimeEvalTensor* output) {
  const T* denominator_data = anet_runtime::micro::GetTensorData<T>(input2);

  // Validate the denominator.
  for (int i = 0; i < anet_runtime::ElementCount(*input2->dims); ++i) {
    if (std::equal_to<T>()(denominator_data[i], 0)) {
      MicroPrintf("Division by 0");
      return kAnetRuntimeError;
    }
  }

  bool requires_broadcast = !anet_runtime::micro::HaveSameShapes(input1, input2);

  if (requires_broadcast) {
    reference_ops::BroadcastBinaryFunction4DSlow<T, T, T>(
        anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorData<T>(input1),
        anet_runtime::micro::GetTensorShape(input2), denominator_data,
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<T>(output), reference_ops::FloorDiv<T>);
  } else {
    reference_ops::BinaryFunction<T, T, T>(
        anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorData<T>(input1),
        anet_runtime::micro::GetTensorShape(input2), denominator_data,
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<T>(output), reference_ops::FloorDiv<T>);
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus FloorDivEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  switch (input1->type) {
    case kAnetRuntimeFloat32: {
      return EvalFloorDiv<float>(context, input1, input2, output);
    }
    default: {
      MicroPrintf("Type '%s' is not supported by FLOOR_DIV.",
                  AnetRuntimeTypeGetName(input1->type));
      return kAnetRuntimeError;
    }
  }
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_FLOOR_DIV() {
  return anet_runtime::micro::RegisterOp(FloorDivInit, FloorDivPrepare, FloorDivEval);
}

}  // namespace micro
}  // namespace anet_runtime
