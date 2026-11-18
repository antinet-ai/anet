#include <cstdint>

#include "anet_runtime/micro/kernels/batch_matmul.h"
#include "anet_runtime/micro/kernels/internal/reference/transpose.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
const int kBatchMatmulInputLhsTensor = 0;
const int kBatchMatmulInputRhsTensor = 1;
const int kBatchMatmulOutputTensor = 0;

AnetRuntimeStatus ReshapeOutputTensor(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                 const RuntimeShape& extended_lhs_shape,
                                 const RuntimeShape& extended_rhs_shape,
                                 bool adj_x, bool adj_y, int output_rank,
                                 AnetRuntimeTensor* output) {
  int64_t orig_size = NumElements(output);

  // make sure the new output dims rank does not exceed the original rank
  ANET_RUNTIME_ENSURE(context, output_rank <= NumDimensions(output));

  // make sure output tensor dims are not in the FlatBuffer
  AnetRuntimeEvalTensor* output_eval =
      anet_runtime::micro::GetEvalOutput(context, node, kBatchMatmulOutputTensor);
  ANET_RUNTIME_ENSURE_OK(context, anet_runtime::micro::CreateWritableTensorDimsWithCopy(
                                 context, output, output_eval));

  // Fill in any broadcast dimensions.
  for (int i = 0; i < output_rank - 2; ++i) {
    const int lhs_dim = extended_lhs_shape.Dims(i);
    const int rhs_dim = extended_rhs_shape.Dims(i);
    int broadcast_dim = lhs_dim;
    if ((lhs_dim != rhs_dim) && (lhs_dim == 1)) {
      broadcast_dim = rhs_dim;
    }
    output->dims->data[i] = broadcast_dim;
  }
  // Fill in the matmul dimensions.
  int lhs_rows_index = adj_x ? output_rank - 1 : output_rank - 2;
  int rhs_cols_index = adj_y ? output_rank - 2 : output_rank - 1;

  output->dims->data[output_rank - 2] = extended_lhs_shape.Dims(lhs_rows_index);
  output->dims->data[output_rank - 1] = extended_rhs_shape.Dims(rhs_cols_index);
  output->dims->size = output_rank;

  // Check that output tensor has not been resized
  // since ANET_MICRO_RUNTIME doesn't support tensor resizing.
  ANET_RUNTIME_ENSURE_EQ(context, orig_size, NumElements(output));

  return kAnetRuntimeOk;
}

template <typename T>
void TransposeRowsColumnsImpl(const AnetRuntimeEvalTensor& tensor_in,
                              AnetRuntimeEvalTensor* tensor_out) {
  const T* input = anet_runtime::micro::GetTensorData<T>(&tensor_in);
  T* output = anet_runtime::micro::GetTensorData<T>(tensor_out);
  RuntimeShape transposed_shape(anet_runtime::micro::GetTensorShape(&tensor_in));
  RuntimeShape shape(transposed_shape);
  TransposeParams params;
  const int rank = shape.DimensionsCount();
  params.perm_count = rank;
  for (int i = 0; i < rank - 2; ++i) {
    params.perm[i] = i;
  }
  // Transpose the last two dimensions.
  params.perm[rank - 2] = rank - 1;
  params.perm[rank - 1] = rank - 2;
  transposed_shape.SetDim(rank - 1, shape.Dims(rank - 2));
  transposed_shape.SetDim(rank - 2, shape.Dims(rank - 1));
  reference_ops::Transpose(params, shape, input, transposed_shape, output);
}

AnetRuntimeStatus TransposeRowsColumns(const AnetRuntimeEvalTensor& tensor_in,
                                  AnetRuntimeEvalTensor* tensor_out) {
  if (tensor_in.type == kAnetRuntimeFloat32) {
    TransposeRowsColumnsImpl<float>(tensor_in, tensor_out);
    return kAnetRuntimeOk;
  } else if (tensor_in.type == kAnetRuntimeInt8) {
    TransposeRowsColumnsImpl<int8_t>(tensor_in, tensor_out);
    return kAnetRuntimeOk;
  } else if (tensor_in.type == kAnetRuntimeInt16) {
    TransposeRowsColumnsImpl<int16_t>(tensor_in, tensor_out);
    return kAnetRuntimeOk;
  } else {
    MicroPrintf(
        "BATCH_MATMUL can only transpose tensors with FLOAT32, INT8, INT16 "
        "type.");
  }
  return kAnetRuntimeError;
}

RuntimeShape SwapRowColumnDims(const RuntimeShape& shape) {
  RuntimeShape swapped_shape(shape);
  const int32_t dims = shape.DimensionsCount();
  swapped_shape.SetDim(dims - 2, shape.Dims(dims - 1));
  swapped_shape.SetDim(dims - 1, shape.Dims(dims - 2));
  return swapped_shape;
}

}  // namespace micro
}  // namespace anet_runtime
