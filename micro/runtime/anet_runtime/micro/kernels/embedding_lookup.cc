// Ops that looks up items from matrix.
//
// Input:
//     Tensor[0]: Row numbers to lookup, dim.size == 1, int32
//     Tensor[1]: 2-dimensional matrix of multi-dimensional items
//                dim.size >= 2, all items are INT8 or FLOAT32.
//                first dimension is row, second dimension is column.
//
// Output:
//   Output.dim[0] == Tensor[0].dim[0], num of lookups
//   Output.dim[1] == Tensor[1].dim[1],  num of items per row
//   Each item in output is a raw bytes copy of the corresponding item in input,
//   or a dequantized value in the case of a INT8 input.
//   When indices are out of bound, the ops will not succeed.
//

#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/kernels/internal/memory_copy.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor_0 = 0;
constexpr int kInputTensor_1 = 1;
constexpr int kOutputTensor = 0;

struct OpData {
  float scale;         // quantization scale for tensor 1
  size_t num_columns;  // number of columns after flattening tensor 1 into 2D
};

AnetRuntimeStatus CalculateOpData(AnetRuntimeContext* context, AnetRuntimeNode* node,
                             const AnetRuntimeTensor* tensor_1,
                             const AnetRuntimeTensor* output) {
  node->user_data = context->AllocatePersistentBuffer(context, sizeof(OpData));
  OpData* op_data = static_cast<OpData*>(node->user_data);
  ANET_RUNTIME_ENSURE(context, op_data != nullptr);

  if (tensor_1->type == kAnetRuntimeInt8 && output->type == kAnetRuntimeFloat32) {
    ANET_RUNTIME_ENSURE_EQ(context, tensor_1->params.zero_point, 0);
    op_data->scale = tensor_1->params.scale;
  }

  op_data->num_columns = tensor_1->dims->data[0] > 0
                             ? NumElements(tensor_1) / tensor_1->dims->data[0]
                             : 0;

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EmbeddingLookUpPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* lookup =
      micro_context->AllocateTempInputTensor(node, kInputTensor_0);
  ANET_RUNTIME_ENSURE(context, lookup != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(lookup), 1);
  ANET_RUNTIME_ENSURE_EQ(context, lookup->type, kAnetRuntimeInt32);

  AnetRuntimeTensor* value =
      micro_context->AllocateTempInputTensor(node, kInputTensor_1);
  ANET_RUNTIME_ENSURE(context, value != nullptr);
  ANET_RUNTIME_ENSURE(context, NumDimensions(value) >= 2);
  ANET_RUNTIME_ENSURE(context,
                 value->type == kAnetRuntimeFloat32 || value->type == kAnetRuntimeInt8);

  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  if (value->type == kAnetRuntimeFloat32) {
    ANET_RUNTIME_ENSURE(context, output->type == kAnetRuntimeFloat32);
  } else {
    ANET_RUNTIME_ENSURE(
        context, output->type == kAnetRuntimeFloat32 || output->type == kAnetRuntimeInt8);
  }

  int computed_dims[RuntimeShape::kMaxSmallSize];
  computed_dims[0] = SizeOfDimension(lookup, 0);
  for (int i = 1; i < NumDimensions(value); i++) {
    computed_dims[i] = SizeOfDimension(value, i);
  }
  ANET_RUNTIME_ENSURE_STATUS(CheckComputedOutputShape(
      context, output, NumDimensions(value), computed_dims));
  // make the output tensor dimensions mutable
  AnetRuntimeEvalTensor* output_eval =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  ANET_RUNTIME_ENSURE_OK(context, anet_runtime::micro::CreateWritableTensorDimsWithCopy(
                                 context, output, output_eval));
  // set the new output dimensions
  output->dims->data[0] = SizeOfDimension(lookup, 0);
  output->dims->data[1] = SizeOfDimension(value, 1);
  for (int i = 2; i < NumDimensions(value); i++) {
    output->dims->data[i] = SizeOfDimension(value, i);
  }
  // check the new output dimensions do not exceed the output data buffer size
  size_t new_dims_size = NumElements(output) * AnetRuntimeTypeGetSize(output->type);
  ANET_RUNTIME_ENSURE(context, new_dims_size <= output->bytes);

  ANET_RUNTIME_ENSURE_OK(context, CalculateOpData(context, node, value, output));

  micro_context->DeallocateTempAnetRuntimeTensor(lookup);
  micro_context->DeallocateTempAnetRuntimeTensor(value);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalSimple(const OpData& op_data, const AnetRuntimeEvalTensor* lookup,
                        const AnetRuntimeEvalTensor* value,
                        AnetRuntimeEvalTensor* output) {
  const int num_rows = value->dims->data[0];
  if (num_rows == 0) {
    // Propagate empty tensor if input is empty
    return kAnetRuntimeOk;
  }
  const size_t row_bytes = op_data.num_columns * AnetRuntimeTypeGetSize(value->type);

  int8_t* output_raw = anet_runtime::micro::GetTensorData<int8_t>(output);
  const int8_t* value_raw = anet_runtime::micro::GetTensorData<int8_t>(value);
  const int32_t* lookup_data = anet_runtime::micro::GetTensorData<int32_t>(lookup);
  for (int i = 0; i < lookup->dims->data[0]; i++) {
    int32_t idx = lookup_data[i];
    if (idx >= num_rows || idx < 0) {
      MicroPrintf(
          "EMBEDDING_LOOKUP: index out of bounds. "
          "Got %d, and bounds are [0, %d]",
          idx, num_rows - 1);
      return kAnetRuntimeError;
    } else {
      anet_runtime::micro::CopyBytes(output_raw + i * row_bytes, value_raw + idx * row_bytes,
                  row_bytes);
    }
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalHybrid(const OpData& op_data, const AnetRuntimeEvalTensor* lookup,
                        const AnetRuntimeEvalTensor* value,
                        AnetRuntimeEvalTensor* output) {
  const int num_rows = value->dims->data[0];
  const size_t num_colums = op_data.num_columns;

  float* output_ptr = anet_runtime::micro::GetTensorData<float>(output);
  const int8_t* value_ptr = anet_runtime::micro::GetTensorData<int8_t>(value);
  const int32_t* lookup_data = anet_runtime::micro::GetTensorData<int32_t>(lookup);

  for (int i = 0; i < lookup->dims->data[0]; i++) {
    int32_t idx = lookup_data[i];
    if (idx >= num_rows || idx < 0) {
      MicroPrintf(
          "EMBEDDING_LOOKUP: index out of bounds. "
          "Got %d, and bounds are [0, %d]",
          idx, num_rows - 1);
      return kAnetRuntimeError;
    } else {
      // Dequantize embedding values.
      Dequantize(&value_ptr[idx * num_colums], num_colums, op_data.scale, 0,
                 &output_ptr[i * num_colums]);
    }
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EmbeddingLookUpEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* lookup =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor_0);
  const AnetRuntimeEvalTensor* value =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor_1);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  OpData& op_data = *static_cast<OpData*>(node->user_data);

  switch (value->type) {
    case kAnetRuntimeFloat32:
      return EvalSimple(op_data, lookup, value, output);
    case kAnetRuntimeInt8:
      if (output->type == kAnetRuntimeFloat32) {
        return EvalHybrid(op_data, lookup, value, output);
      } else {
        return EvalSimple(op_data, lookup, value, output);
      }
    default:
      MicroPrintf("EMBEDDING_LOOKUP only supports FLOAT32 and INT8, got %s.",
                  AnetRuntimeTypeGetName(output->type));
      return kAnetRuntimeError;
  }
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_EMBEDDING_LOOKUP() {
  return anet_runtime::micro::RegisterOp(nullptr, EmbeddingLookUpPrepare,
                                   EmbeddingLookUpEval);
}

}  // namespace micro
}  // namespace anet_runtime
