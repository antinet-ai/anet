#include "anet_runtime/micro/kernels/internal/reference/slice.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kBeginTensor = 1;
constexpr int kSizeTensor = 2;
constexpr int kOutputTensor = 0;

const int kMaxDim = 5;

template <typename T>
void GetBeginAndSizeVectors(int dimensions, const AnetRuntimeEvalTensor* begin,
                            const AnetRuntimeEvalTensor* size, int32_t* begins,
                            int32_t* sizes) {
  int offset = kMaxDim - dimensions;
  for (int idx = 0; idx < dimensions; ++idx) {
    begins[offset + idx] = anet_runtime::micro::GetTensorData<T>(begin)[idx];
    sizes[offset + idx] = anet_runtime::micro::GetTensorData<T>(size)[idx];
  }
}

AnetRuntimeStatus SlicePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 3);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* begin =
      micro_context->AllocateTempInputTensor(node, kBeginTensor);
  ANET_RUNTIME_ENSURE(context, begin != nullptr);
  AnetRuntimeTensor* size =
      micro_context->AllocateTempInputTensor(node, kSizeTensor);
  ANET_RUNTIME_ENSURE(context, size != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, begin->type, size->type);
  ANET_RUNTIME_ENSURE(context, begin->type == kAnetRuntimeInt32 ||
                                   begin->type == kAnetRuntimeInt64);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(begin), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(size), 1);
  const int input_rank = NumDimensions(input);
  ANET_RUNTIME_ENSURE(context, input_rank <= kMaxDim);
  ANET_RUNTIME_ENSURE_EQ(context, NumElements(begin), input_rank);
  ANET_RUNTIME_ENSURE_EQ(context, NumElements(size), input_rank);

  // The output's shape is fixed in the model, so the slice it was made with
  // must be known here to keep the evaluation inside both tensors.
  ANET_RUNTIME_ENSURE(context,
                      begin->data.raw != nullptr && size->data.raw != nullptr);
  int64_t slice_elements = 1;
  for (int dimension = 0; dimension < input_rank; ++dimension) {
    const int64_t start = begin->type == kAnetRuntimeInt32
                              ? GetTensorData<int32_t>(begin)[dimension]
                              : GetTensorData<int64_t>(begin)[dimension];
    int64_t length = size->type == kAnetRuntimeInt32
                         ? GetTensorData<int32_t>(size)[dimension]
                         : GetTensorData<int64_t>(size)[dimension];
    const int64_t input_size = SizeOfDimension(input, dimension);
    ANET_RUNTIME_ENSURE(context, start >= 0 && start <= input_size);
    if (length == -1) {
      length = input_size - start;
    }
    ANET_RUNTIME_ENSURE(context, length >= 0 && start + length <= input_size);
    slice_elements *= length;
  }
  // Evaluation writes the slice's elements one after another into the output.
  ANET_RUNTIME_ENSURE(context, NumElements(output) == slice_elements);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(begin);
  micro_context->DeallocateTempAnetRuntimeTensor(size);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus SliceEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* begin =
      anet_runtime::micro::GetEvalInput(context, node, kBeginTensor);
  const AnetRuntimeEvalTensor* size =
      anet_runtime::micro::GetEvalInput(context, node, kSizeTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  anet_runtime::micro::SliceParams op_params;
  op_params.begin_count = kMaxDim;
  op_params.size_count = kMaxDim;
  for (int i = 0; i < kMaxDim; ++i) {
    op_params.begin[i] = 0;
    op_params.size[i] = 1;
  }

  if (begin->type == kAnetRuntimeInt32) {
    GetBeginAndSizeVectors<int32_t>(input->dims->size, begin, size,
                                    op_params.begin, op_params.size);
  } else if (begin->type == kAnetRuntimeInt64) {
    GetBeginAndSizeVectors<int64_t>(input->dims->size, begin, size,
                                    op_params.begin, op_params.size);
  } else {
    MicroPrintf("Begin tensor type %s (%d) not supported.",
                AnetRuntimeTypeGetName(input->type), input->type);
    return kAnetRuntimeError;
  }

  switch (input->type) {
    case kAnetRuntimeFloat32:
      reference_ops::Slice<float>(op_params,
                                  anet_runtime::micro::GetTensorShape(input),
                                  anet_runtime::micro::GetTensorData<float>(input),
                                  anet_runtime::micro::GetTensorShape(output),
                                  anet_runtime::micro::GetTensorData<float>(output));
      break;
    case kAnetRuntimeInt32:
      reference_ops::Slice<int32_t>(
          op_params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int32_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int32_t>(output));
      break;
    case kAnetRuntimeInt8:
      reference_ops::Slice<int8_t>(
          op_params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int8_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int8_t>(output));
      break;
    case kAnetRuntimeInt16:
      reference_ops::Slice<int16_t>(
          op_params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int16_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int16_t>(output));
      break;
    case kAnetRuntimeBool:
      reference_ops::Slice<bool>(op_params,
                                 anet_runtime::micro::GetTensorShape(input),
                                 anet_runtime::micro::GetTensorData<bool>(input),
                                 anet_runtime::micro::GetTensorShape(output),
                                 anet_runtime::micro::GetTensorData<bool>(output));
      break;
    default:
      MicroPrintf("Input tensor type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(input->type), input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SLICE() {
  return anet_runtime::micro::RegisterOp(nullptr, SlicePrepare, SliceEval);
}

}  // namespace micro
}  // namespace anet_runtime
