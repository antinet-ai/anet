#include "anet_runtime/micro/kernels/internal/reference/select.h"

#include <stddef.h>
#include <stdint.h>

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensorCondition = 0;
constexpr int kInputTensorX = 1;
constexpr int kInputTensorY = 2;
constexpr int kOutputTensor = 0;

struct OpData {
  bool requires_broadcast;
};

void* SelectInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  auto* data = static_cast<OpData*>(
      context->AllocatePersistentBuffer(context, sizeof(OpData)));
  data->requires_broadcast = false;
  return data;
}

AnetRuntimeStatus CheckBroadcastShape(AnetRuntimeContext* context,
                                 const AnetRuntimeTensor* input1,
                                 const AnetRuntimeTensor* input2,
                                 const AnetRuntimeTensor* input3,
                                 const AnetRuntimeIntArray* output_shape) {
  const int dims1 = NumDimensions(input1);
  const int dims2 = NumDimensions(input2);
  const int dims3 = NumDimensions(input3);
  const int out_dims = std::max(std::max(dims1, dims2), dims3);
  ANET_RUNTIME_ENSURE_EQ(context, out_dims, output_shape->size);

  for (int i = 0; i < out_dims; ++i) {
    const int d1 = i >= dims1 ? 1 : SizeOfDimension(input1, dims1 - i - 1);
    const int d2 = i >= dims2 ? 1 : SizeOfDimension(input2, dims2 - i - 1);
    const int d3 = i >= dims3 ? 1 : SizeOfDimension(input3, dims3 - i - 1);
    const int min_value = std::min(std::min(d1, d2), d3);
    int max_value = std::max(std::max(d1, d2), d3);
    // If one dimension is 0, others must be 0 or 1.
    if (min_value == 0) max_value = 0;
    if (!(d1 == 1 || d1 == max_value) || !(d2 == 1 || d2 == max_value) ||
        !(d3 == 1 || d3 == max_value)) {
      MicroPrintf("Given shapes are not broadcastable.");
      return kAnetRuntimeError;
    }
    ANET_RUNTIME_ENSURE_EQ(context, output_shape->data[out_dims - i - 1], max_value);
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus SelectPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpData* data = reinterpret_cast<OpData*>(node->user_data);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 3);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input_condition =
      micro_context->AllocateTempInputTensor(node, kInputTensorCondition);
  ANET_RUNTIME_ENSURE(context, input_condition != nullptr);

  AnetRuntimeTensor* input_x =
      micro_context->AllocateTempInputTensor(node, kInputTensorX);
  ANET_RUNTIME_ENSURE(context, input_x != nullptr);

  AnetRuntimeTensor* input_y =
      micro_context->AllocateTempInputTensor(node, kInputTensorY);
  ANET_RUNTIME_ENSURE(context, input_y != nullptr);

  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  // Input must be bool.
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input_condition->type, kAnetRuntimeBool);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input_x->type, input_y->type);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, input_x->type);

  // Respect the original output shape when there are mixed shapes to represent
  // a scalar data.
  bool possible_mixed_scaler =
      GetTensorShape(input_condition).FlatSize() == 1 &&
      GetTensorShape(input_x).FlatSize() == 1 &&
      GetTensorShape(input_y).FlatSize() == 1 &&
      GetTensorShape(output).FlatSize() == 1;

  bool same_shape = HaveSameShapes(input_condition, input_x) &&
                    HaveSameShapes(input_x, input_y);
  if (!same_shape && !possible_mixed_scaler) {
    ANET_RUNTIME_ENSURE_OK(
        context, CheckBroadcastShape(context, input_condition, input_x, input_y,
                                     output->dims));
    data->requires_broadcast = true;
  } else {
    // The element-wise evaluation walks the output's elements through all
    // three inputs.
    ANET_RUNTIME_ENSURE(context, NumElements(output) == NumElements(input_x));
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input_condition);
  micro_context->DeallocateTempAnetRuntimeTensor(input_x);
  micro_context->DeallocateTempAnetRuntimeTensor(input_y);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

template <typename T>
void CallSelect(const AnetRuntimeEvalTensor* input_condition,
                const AnetRuntimeEvalTensor* input_x,
                const AnetRuntimeEvalTensor* input_y, AnetRuntimeEvalTensor* output,
                bool need_broadcast) {
  using Func = decltype(reference_ops::Select<bool, T>)*;
  Func select_func;
  if (need_broadcast) {
    select_func = reference_ops::BroadcastSelect5DSlow<bool, T>;
  } else {
    select_func = reference_ops::Select<bool, T>;
  }

  select_func(anet_runtime::micro::GetTensorShape(input_condition),
              anet_runtime::micro::GetTensorData<bool>(input_condition),
              anet_runtime::micro::GetTensorShape(input_x),
              anet_runtime::micro::GetTensorData<T>(input_x),
              anet_runtime::micro::GetTensorShape(input_y),
              anet_runtime::micro::GetTensorData<T>(input_y),
              anet_runtime::micro::GetTensorShape(output),
              anet_runtime::micro::GetTensorData<T>(output));
}

AnetRuntimeStatus SelectEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpData* data = static_cast<OpData*>(node->user_data);

  const AnetRuntimeEvalTensor* input_condition =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensorCondition);

  const AnetRuntimeEvalTensor* input_x =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensorX);

  const AnetRuntimeEvalTensor* input_y =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensorY);

  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  switch (input_x->type) {
    case kAnetRuntimeFloat32:
      CallSelect<float>(input_condition, input_x, input_y, output,
                        data->requires_broadcast);
      break;
    case kAnetRuntimeInt8:
      CallSelect<int8_t>(input_condition, input_x, input_y, output,
                         data->requires_broadcast);
      break;
    case kAnetRuntimeInt16:
      CallSelect<int16_t>(input_condition, input_x, input_y, output,
                          data->requires_broadcast);
      break;
    default:
      MicroPrintf("Does not support type other than %s, but got %s",
                  "int8|int16|float32", AnetRuntimeTypeGetName(input_x->type));
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

// SelectV2 op selects values of 'x' if the corresponding value of 'condition'
// is true or the value of 'y' if false. There are valid condition input sizes:
//
// 1. Either the same shape (in which case the select is elementwise), or
// 2. Broadcastable shapes between 'condition', 'x' and 'y'.
ANET_MICRO_RUNTIMERegistration Register_SELECT_V2() {
  return RegisterOp(SelectInit, SelectPrepare, SelectEval);
}

}  // namespace micro
}  // namespace anet_runtime
