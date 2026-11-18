#if defined(VISION_P6)

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/reference/reduce.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_reduce.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
inline void OperandDims4D(uint32_t* dims, AnetRuntimeTensor* opnd) {
  for (int i = NumDimensions(opnd) - 1, j = 0; i >= 0; i--, j++) {
    dims[j] = SizeOfDimension(opnd, i);
  }
  return;
}

// This function is duplicated from reference/reduce.h
// This method parses the input 'axis' to remove duplicates and handle negative
// values, and returns a valid 'out_axis'
inline bool ResolveAxis(const int num_dims, const int* axis,
                        const int64_t num_axis, int* out_axis,
                        int* out_num_axis) {
  *out_num_axis = 0;  // Just in case.
  // Short-circuit axis resolution for scalars; the axis will go unused.
  if (num_dims == 0) {
    return true;
  }
  // o(n^2) is fine since out_num_axis should be really small, mostly <= 4
  for (int64_t idx = 0; idx < num_axis; ++idx) {
    // Handle negative index. A positive index 'p_idx' can be represented as a
    // negative index 'n_idx' as: n_idx = p_idx-num_dims
    // eg: For num_dims=3, [0, 1, 2] is the same as [-3, -2, -1]  */
    int current = axis[idx] < 0 ? (axis[idx] + num_dims) : axis[idx];
    ANET_RUNTIME_DCHECK(current >= 0 && current < num_dims);
    if (current < 0 || current >= num_dims) {
      return false;
    }
    bool is_dup = false;
    for (int j = 0; j < *out_num_axis; ++j) {
      if (out_axis[j] == current) {
        is_dup = true;
        break;
      }
    }
    if (!is_dup) {
      out_axis[*out_num_axis] = current;
      *out_num_axis += 1;
    }
  }
  return true;
}

AnetRuntimeStatus ReducePrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  XtensaReduceOpData* data =
      reinterpret_cast<XtensaReduceOpData*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kReduceInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kReduceOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* axis =
      micro_context->AllocateTempInputTensor(node, kReduceAxisTensor);
  ANET_RUNTIME_ENSURE(context, axis != nullptr);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  if (input->type == kAnetRuntimeInt8) {
    const OpDataReduce& op_data = data->reference_op_data;
    ANET_RUNTIME_ENSURE_EQ(context, static_cast<double>(op_data.input_scale),
                      static_cast<double>(op_data.output_scale));
    ANET_RUNTIME_ENSURE_EQ(context, op_data.input_zp, op_data.output_zp);
  }

  uint32_t input_dims[4] = {1, 1, 1, 1};
  uint32_t output_dims[4] = {1, 1, 1, 1};
  uint32_t should_reduce_r[4] = {0, 0, 0, 0};
  int32_t resolved_axis[4] = {0, 0, 0, 0};
  OperandDims4D(input_dims, input);
  OperandDims4D(output_dims, output);

  const int input_rank = NumDimensions(input);
  // Interpret an axis tensor with null dimensions as a scalar
  int num_axis = static_cast<int>(ElementCount(*axis->dims));
  // Resolve axis.
  int num_resolved_axis = 0;
  if (!ResolveAxis(input->dims->size, axis->data.i32, num_axis, resolved_axis,
                   &num_resolved_axis)) {
    return kAnetRuntimeError;
  }

  // ResolveAxis should eliminate dupes and negative axis, so the number of axis
  // should be no greater than the input rank.
  ANET_RUNTIME_DCHECK(num_resolved_axis <= input_rank);

  bool should_reduce[4] = {false, false, false, false};

  for (int32_t i = 0; i < num_resolved_axis; ++i) {
    int32_t axis_d = resolved_axis[i];
    should_reduce[axis_d] = true;
  }

  // reverse axes and align it to dimension 0 as OperandDims4D
  for (int axis_i = 0; axis_i < input_rank; ++axis_i) {
    should_reduce_r[input_rank - 1 - axis_i] =
        static_cast<uint32_t>(should_reduce[axis_i]);
  }

  uint32_t context_size = 0;
  uint32_t status = xiReduceGetMemReqd_Context(&context_size);
  if (!status && context_size) {
    void* context_data =
        context->AllocatePersistentBuffer(context, context_size);
    if (context_data == nullptr) {
      return kAnetRuntimeError;
    }
    data->p_context = reinterpret_cast<uint8_t*>(context_data);
    data->context_size = context_size;
  }

  status = xiReduceSetContext(data->p_context, data->context_size, input_dims,
                              output_dims, should_reduce_r);

  if (status) {
    return kAnetRuntimeError;
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ReduceEvalVision(const XtensaReduceOpData& data,
                              const AnetRuntimeEvalTensor* input,
                              AnetRuntimeEvalTensor* output) {
  const uint32_t input_size = NumElements(input->dims);
  const uint32_t output_size = NumElements(output->dims);

  xiReduce(data.p_context, data.context_size,
           const_cast<int8_t*>(anet_runtime::micro::GetTensorData<int8_t>(input)),
           input_size, anet_runtime::micro::GetTensorData<int8_t>(output),
           output_size);
  return kAnetRuntimeOk;
}
}  // namespace micro
}  // namespace anet_runtime
#endif  // defined(VISION_P6)
