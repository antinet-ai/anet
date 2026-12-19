#include "anet_runtime/micro/kernels/internal/reference/transpose.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/transpose.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus TransposePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  TransposeContext op_context(context, node);
  ANET_RUNTIME_ENSURE(context, op_context.input != nullptr);
  ANET_RUNTIME_ENSURE(context, op_context.perm != nullptr);
  ANET_RUNTIME_ENSURE(context, op_context.output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, op_context.perm->type,
                               kAnetRuntimeInt32);

  // Ensure validity of input tensor.
  ANET_RUNTIME_ENSURE_MSG(context, NumDimensions(op_context.input) <= 5,
                     "Transpose op only supports 1D-5D input arrays.");
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, op_context.input->type,
                          op_context.output->type);
  ANET_RUNTIME_ENSURE_MSG(context, IsConstantTensor(op_context.perm),
                     "Non-constant >perm< tensor is not supported");

  int dims = NumDimensions(op_context.input);
  const int32_t* perm_data = GetTensorData<int32_t>(op_context.perm);

  // Ensure validity of the permutations tensor as a 1D tensor.
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(op_context.perm), 1);
  ANET_RUNTIME_ENSURE_EQ(context, op_context.perm->dims->data[0], dims);
  for (int idx = 0; idx < dims; ++idx) {
    ANET_RUNTIME_ENSURE_MSG(context, (perm_data[idx] >= 0 && perm_data[idx] < dims),
                       "Transpose op permutations array is out of bounds.");
  }
  // Evaluation walks the output in the input's dimensions taken in the
  // permutation's order.
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(op_context.output), dims);
  for (int idx = 0; idx < dims; ++idx) {
    ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(op_context.output, idx),
                           SizeOfDimension(op_context.input, perm_data[idx]));
  }

  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
