#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
namespace {

struct OpDataMirrorPad {
  int input_dims;
  int output_size;
  int offset;
  int output_dims_num_elements_buffer_index;
  int input_dims_num_elements_buffer_index;
};

// Helper method that fills the left and right pads.
template <typename T>
inline void GetPadding(const T* data, int offset, int64_t* left_pad,
                       int64_t* right_pad) {
  *left_pad = static_cast<int64_t>(*(data + offset * 2));
  *right_pad = static_cast<int64_t>(*(data + offset * 2 + 1));
}

// Given dimension index and the left/right padding.
// Returns the corresponding dimension in the input array.
inline int GetInputDimension(int padded_dimension, int left_pad, int right_pad,
                             int input_dim_size, int offset) {
  if (padded_dimension < left_pad) {
    const int original_ind = left_pad + offset - 1;
    return original_ind - (std::min(padded_dimension, original_ind - offset));
  }
  padded_dimension -= left_pad;
  if (padded_dimension >= input_dim_size) {
    padded_dimension -= input_dim_size;
    const int original_ind = input_dim_size - (1 + offset);
    return original_ind - std::min(padded_dimension, original_ind);
  }
  return padded_dimension;
}

// Given and index in output array, returns the index of the value
// in input array.
int GetFlatIndex(int index, int num_dims,
                 const AnetRuntimeEvalTensor* padding_matrix,
                 const AnetRuntimeIntArray* input_dims,
                 int* output_dims_num_elements, int* input_dims_num_elements,
                 const int offset) {
  int flat_index = 0;
  int64_t left_pad = 0, right_pad = 0, dimension_index, index_in_input;

  for (int i = 0; i < num_dims; ++i) {
    switch (padding_matrix->type) {
      case kAnetRuntimeInt32:
        GetPadding(padding_matrix->data.i32, i, &left_pad, &right_pad);
        break;
      case kAnetRuntimeInt64:
        GetPadding(padding_matrix->data.i64, i, &left_pad, &right_pad);
        break;
      default:
        break;
    }
    dimension_index = index / output_dims_num_elements[i];

    index_in_input = GetInputDimension(dimension_index, left_pad, right_pad,
                                       input_dims->data[i], offset);

    flat_index += index_in_input * (input_dims_num_elements)[i];
    index %= output_dims_num_elements[i];
  }

  return flat_index;
}

template <typename T>
void MirrorPad(const AnetRuntimeEvalTensor* padding_matrix,
               const AnetRuntimeIntArray* input_dims, int* output_dims_num_elements,
               int* input_dims_num_elements, const T* input_data,
               T* output_data, const int offset, const int num_dims,
               const int output_size) {
  for (int i = 0; i < output_size; ++i) {
    output_data[i] = input_data[GetFlatIndex(
        i, num_dims, padding_matrix, input_dims, output_dims_num_elements,
        input_dims_num_elements, offset)];
  }
}

AnetRuntimeStatus MirrorPadEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  AnetRuntimeStatus status = kAnetRuntimeOk;
  const OpDataMirrorPad* data =
      static_cast<const OpDataMirrorPad*>(node->user_data);

  const AnetRuntimeEvalTensor* input_tensor =
      anet_runtime::micro::GetEvalInput(context, node, 0);
  const AnetRuntimeEvalTensor* padding_matrix =
      anet_runtime::micro::GetEvalInput(context, node, 1);

  AnetRuntimeEvalTensor* output_tensor =
      anet_runtime::micro::GetEvalOutput(context, node, 0);
  const int input_dims = data->input_dims;
  const int output_size = data->output_size;

  int* input_dims_num_elements = (int*)context->GetScratchBuffer(
      context, data->input_dims_num_elements_buffer_index);
  int* output_dims_num_elements = (int*)context->GetScratchBuffer(
      context, data->output_dims_num_elements_buffer_index);

  for (int i = 0; i < input_dims; i++) {
    output_dims_num_elements[i] = 1;
    input_dims_num_elements[i] = 1;
  }

  for (int i = input_dims - 2; i >= 0; i--) {
    output_dims_num_elements[i] =
        output_dims_num_elements[i + 1] * output_tensor->dims->data[i + 1];

    input_dims_num_elements[i] =
        input_dims_num_elements[i + 1] * input_tensor->dims->data[i + 1];
  }

  switch (output_tensor->type) {
    case kAnetRuntimeFloat32: {
      MirrorPad(padding_matrix, input_tensor->dims, output_dims_num_elements,
                input_dims_num_elements,
                anet_runtime::micro::GetTensorData<float>(input_tensor),
                anet_runtime::micro::GetTensorData<float>(output_tensor),
                data->offset, input_dims, output_size);
      break;
    }
    case kAnetRuntimeInt8: {
      MirrorPad(padding_matrix, input_tensor->dims, output_dims_num_elements,
                input_dims_num_elements,
                anet_runtime::micro::GetTensorData<int8_t>(input_tensor),
                anet_runtime::micro::GetTensorData<int8_t>(output_tensor),
                data->offset, input_dims, output_size);
      break;
    }
    default:
      status = kAnetRuntimeError;
      break;
  }

#undef ANET_RUNTIME_MIRROR_PAD

  return status;
}

void* MirrorPadInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataMirrorPad));
}

// The evaluation maps every output index back into the input through the
// paddings, which stays inside the input only when each output dimension is
// the input dimension plus both paddings and no padding exceeds what the mode
// can mirror. The paddings are model constants, so they are checked here.
AnetRuntimeStatus CheckMirrorPaddings(AnetRuntimeContext* context,
                                      const AnetRuntimeTensor* input_tensor,
                                      const AnetRuntimeTensor* padding_matrix,
                                      const AnetRuntimeTensor* output_tensor,
                                      int offset) {
  ANET_RUNTIME_ENSURE(context, padding_matrix->type == kAnetRuntimeInt32 ||
                                   padding_matrix->type == kAnetRuntimeInt64);
  ANET_RUNTIME_ENSURE(context, padding_matrix->data.raw != nullptr);
  for (int dimension = 0; dimension < NumDimensions(input_tensor);
       ++dimension) {
    int64_t left_pad = 0;
    int64_t right_pad = 0;
    if (padding_matrix->type == kAnetRuntimeInt32) {
      GetPadding(padding_matrix->data.i32, dimension, &left_pad, &right_pad);
    } else {
      GetPadding(padding_matrix->data.i64, dimension, &left_pad, &right_pad);
    }
    const int64_t input_size = SizeOfDimension(input_tensor, dimension);
    const int64_t largest_pad = input_size - offset;
    ANET_RUNTIME_ENSURE(context, left_pad >= 0 && left_pad <= largest_pad);
    ANET_RUNTIME_ENSURE(context, right_pad >= 0 && right_pad <= largest_pad);
    ANET_RUNTIME_ENSURE(context, SizeOfDimension(output_tensor, dimension) ==
                                     input_size + left_pad + right_pad);
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MirrorPadPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  OpDataMirrorPad* data = static_cast<OpDataMirrorPad*>(node->user_data);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input_tensor = micro_context->AllocateTempInputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, input_tensor != nullptr);
  AnetRuntimeTensor* padding_matrix =
      micro_context->AllocateTempInputTensor(node, 1);
  ANET_RUNTIME_ENSURE(context, padding_matrix != nullptr);
  AnetRuntimeTensor* output_tensor =
      micro_context->AllocateTempOutputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, output_tensor != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input_tensor->type,
                               output_tensor->type);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output_tensor),
                         NumDimensions(input_tensor));

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(padding_matrix), 2);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(padding_matrix, 0),
                    NumDimensions(input_tensor));
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(padding_matrix, 1), 2);
  auto* params =
      reinterpret_cast<AnetRuntimeMirrorPaddingParams*>(node->builtin_data);
  if (params == nullptr) {
    return kAnetRuntimeError;
  }

  data->offset =
      params->mode != AnetRuntimeMirrorPaddingMode::kAnetRuntimeMirrorPaddingReflect ? 0
                                                                           : 1;
  ANET_RUNTIME_ENSURE_STATUS(CheckMirrorPaddings(
      context, input_tensor, padding_matrix, output_tensor, data->offset));
  data->input_dims = NumDimensions(input_tensor);
  data->output_size = NumElements(output_tensor);

  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, data->input_dims * sizeof(int),
      &data->output_dims_num_elements_buffer_index));
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, data->input_dims * sizeof(int),
      &data->input_dims_num_elements_buffer_index));

  micro_context->DeallocateTempAnetRuntimeTensor(input_tensor);
  micro_context->DeallocateTempAnetRuntimeTensor(padding_matrix);
  micro_context->DeallocateTempAnetRuntimeTensor(output_tensor);
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_MIRROR_PAD() {
  return anet_runtime::micro::RegisterOp(MirrorPadInit, MirrorPadPrepare,
                                   MirrorPadEval);
}

}  // namespace micro
}  // namespace anet_runtime
