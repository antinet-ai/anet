#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/kernels/internal/memory_copy.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kParams = 0;
constexpr int kIndices = 1;
constexpr int kOutputTensor = 0;
constexpr int MAX_INDICES_ND = 5;

AnetRuntimeStatus GatherNdPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  AnetRuntimeTensor* params = micro_context->AllocateTempInputTensor(node, kParams);
  ANET_RUNTIME_ENSURE(context, params != nullptr);
  AnetRuntimeTensor* indices =
      micro_context->AllocateTempInputTensor(node, kIndices);
  ANET_RUNTIME_ENSURE(context, indices != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  switch (params->type) {
    case kAnetRuntimeFloat32:
    case kAnetRuntimeInt8:
      break;
    default:
      MicroPrintf("Params of type '%s' are not supported by gather_nd.",
                  AnetRuntimeTypeGetName(params->type));
      return kAnetRuntimeError;
      break;
  }
  switch (indices->type) {
    case kAnetRuntimeInt32:
      break;
    default:
      MicroPrintf("Indices of type '%s' are not supported by gather_nd.",
                  AnetRuntimeTypeGetName(indices->type));
      return kAnetRuntimeError;
  }

  const int params_rank = NumDimensions(params);
  const int indices_rank = NumDimensions(indices);
  const int indices_nd = SizeOfDimension(indices, indices_rank - 1);
  if (params_rank < 1) {
    MicroPrintf("Params must be at least a vector.");
    return kAnetRuntimeError;
  }
  if (indices_rank < 1) {
    MicroPrintf("Indices must be at least a vector.");
    return kAnetRuntimeError;
  }
  if (indices_nd > params_rank) {
    MicroPrintf("Index innermost dimension length must be <= params rank.");
    return kAnetRuntimeError;
  }
  if (indices_nd > MAX_INDICES_ND) {
    MicroPrintf("Index innermost dimension length must not exceed %d.",
                MAX_INDICES_ND);
    return kAnetRuntimeError;
  }

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, params->type);
  // Evaluation divides the parameters' element count by each indexed dimension.
  for (int i = 0; i < indices_nd; ++i) {
    ANET_RUNTIME_ENSURE(context, SizeOfDimension(params, i) > 0);
  }

  // The result shape is indices.shape[:-1] + params.shape[indices.shape[-1]:].
  int computed_dims[RuntimeShape::kMaxSmallSize * 2];
  int computed_rank = 0;
  for (int i = 0; i < indices_rank - 1; ++i) {
    computed_dims[computed_rank++] = indices->dims->data[i];
  }
  for (int i = indices_nd; i < params_rank; ++i) {
    computed_dims[computed_rank++] = params->dims->data[i];
  }
  ANET_RUNTIME_ENSURE_STATUS(
      CheckComputedOutputShape(context, output, computed_rank, computed_dims));

  // The tensor output dims must be relocated
  // from the FlatBuffer to the persistent storage arena.
  AnetRuntimeEvalTensor* output_eval =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  ANET_RUNTIME_ENSURE_OK(context, anet_runtime::micro::CreateWritableTensorDimsWithCopy(
                                 context, output, output_eval));

  // ANET_MICRO_RUNTIME gather_nd does not create the output tensor, but it needs to ensure
  // that the output shape is correct. The result shape is
  // indices.shape[:-1] + params.shape[indices.shape[-1]:]
  AnetRuntimeIntArray* output_shape = output->dims;
  int output_index = 0;
  for (int i = 0; i < indices_rank - 1; ++i) {
    output_shape->data[output_index++] = indices->dims->data[i];
  }
  for (int i = indices_nd; i < params_rank; ++i) {
    output_shape->data[output_index++] = params->dims->data[i];
  }
  output_shape->size = output_index;

  micro_context->DeallocateTempAnetRuntimeTensor(params);
  micro_context->DeallocateTempAnetRuntimeTensor(indices);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

template <typename ParamsT, typename IndicesT>
AnetRuntimeStatus GatherNd(const AnetRuntimeEvalTensor* params,
                      const AnetRuntimeEvalTensor* indices,
                      AnetRuntimeEvalTensor* output) {
  const int indices_dims = indices->dims->size;
  const int indices_nd = indices->dims->data[indices_dims - 1];
  const int params_dims = params->dims->size;
  const IndicesT* index_data = anet_runtime::micro::GetTensorData<IndicesT>(indices);
  const ParamsT* param_data = anet_runtime::micro::GetTensorData<ParamsT>(params);
  ParamsT* output_data = anet_runtime::micro::GetTensorData<ParamsT>(output);

  int n_slices = 1;
  for (int i = 0; i < indices_dims - 1; ++i) {
    n_slices *= indices->dims->data[i];
  }

  // If indices[-1] == params.rank, fetch single elements.
  // If indices[-1] < params.rank, fetch slices.
  int slice_size = 1;
  for (int i = indices_nd; i < params_dims; ++i) {
    slice_size *= params->dims->data[i];
  }

  int params_flat_size = ElementCount(*params->dims);
  int remain_flat_size = params_flat_size;

  // Number of elements per dimension
  int dims_to_count[MAX_INDICES_ND];
  for (int i = 0; i < indices_nd; ++i) {
    dims_to_count[i] = remain_flat_size / params->dims->data[i];
    remain_flat_size = dims_to_count[i];
  }

  for (int i = 0; i < n_slices; ++i) {
    // The indices come from the model's data, so the position is summed in 64
    // bits and refused below when it falls outside the parameters.
    int64_t from_pos = 0;
    for (int j = 0; j < indices_nd; ++j) {
      int offset = i * indices_nd + j;
      IndicesT index = index_data[offset];
      from_pos += static_cast<int64_t>(index) * dims_to_count[j];
    }
    if (from_pos < 0 || from_pos > params_flat_size - slice_size) {
      return kAnetRuntimeError;
    }
    anet_runtime::micro::CopyBytes(output_data + i * slice_size, param_data + from_pos,
                sizeof(ParamsT) * slice_size);
  }
  return kAnetRuntimeOk;
}

template <typename IndicesT>
AnetRuntimeStatus EvalGatherNd(AnetRuntimeContext* context,
                          const AnetRuntimeEvalTensor* params,
                          const AnetRuntimeEvalTensor* indices,
                          AnetRuntimeEvalTensor* output) {
  AnetRuntimeStatus status = kAnetRuntimeError;
  switch (params->type) {
    case kAnetRuntimeFloat32:
      status = GatherNd<float, IndicesT>(params, indices, output);
      break;
    case kAnetRuntimeInt8:
      status = GatherNd<int8_t, IndicesT>(params, indices, output);
      break;
    default:
      MicroPrintf("Params type '%s' are not supported by gather_nd.",
                  AnetRuntimeTypeGetName(params->type));
      return kAnetRuntimeError;
  }
  if (status != kAnetRuntimeOk) {
    MicroPrintf("gather_nd index out of bounds");
  }
  return status;
}

AnetRuntimeStatus GatherNdEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* params =
      anet_runtime::micro::GetEvalInput(context, node, kParams);
  const AnetRuntimeEvalTensor* indices =
      anet_runtime::micro::GetEvalInput(context, node, kIndices);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  switch (indices->type) {
    case kAnetRuntimeInt32:
      return EvalGatherNd<int32_t>(context, params, indices, output);
      break;
    default:
      MicroPrintf("Indices of type '%s' are not supported by gather_nd.",
                  AnetRuntimeTypeGetName(indices->type));
      return kAnetRuntimeError;
  }
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_GATHER_ND() {
  return anet_runtime::micro::RegisterOp(nullptr, GatherNdPrepare, GatherNdEval);
}

}  // namespace micro
}  // namespace anet_runtime
