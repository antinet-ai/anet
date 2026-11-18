#include "anet_runtime/micro/kernels/maximum_minimum.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/reference/maximum_minimum.h"
#include "anet_runtime/micro/kernels/internal/runtime_shape.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)

inline constexpr int kMaxBroadcastDims = 8;

struct OpData {
  int input1_dims[kMaxBroadcastDims];
  int input2_dims[kMaxBroadcastDims];
  int output_extents[kMaxBroadcastDims];
#if defined(HIFI4) || defined(HIFI5)
  int input1_strides[kMaxBroadcastDims];
  int input2_strides[kMaxBroadcastDims];
#endif  // defined(HIFI4) || defined(HIFI5)
  int broadcast_dims;
  int output_flat_size;
  bool requires_broadcast;
  bool input1_matches_output;
  bool input2_matches_output;
};

template <typename OpType>
int ExecElemKernelInt8(int8_t* out_data, const int8_t* in1_data,
                       const int8_t* in2_data, int num_elements) {
  if constexpr (std::is_same<OpType, MinimumOp>::value) {
    return xa_nn_elm_min_8x8_8(out_data, in1_data, in2_data, num_elements);
  } else if constexpr (std::is_same<OpType, MaximumOp>::value) {
    return xa_nn_elm_max_8x8_8(out_data, in1_data, in2_data, num_elements);
  } else {
    return -1;
  }
}

void ExtendDims(const RuntimeShape& shape, int ndims, int* extended_dims) {
  const int dims_count = shape.DimensionsCount();
  ANET_RUNTIME_DCHECK_GE(dims_count, 0);
  ANET_RUNTIME_DCHECK_LE(dims_count, ndims);
  const int pad = ndims - dims_count;
  for (int i = 0; i < ndims; ++i) {
    extended_dims[i] = (i < pad) ? 1 : shape.Dims(i - pad);
  }
}

bool MatchesExtents(const int* dims, const int* extents, int ndims) {
  for (int i = 0; i < ndims; ++i) {
    if (dims[i] != extents[i]) {
      return false;
    }
  }
  return true;
}

#if defined(HIFI4) || defined(HIFI5)
void ComputeBroadcastStrides(const int* extended_dims,
                             const int* output_extents, int ndims,
                             int* strides) {
  int stride = 1;
  for (int i = ndims - 1; i >= 0; --i) {
    strides[i] = (extended_dims[i] == output_extents[i]) ? stride : 0;
    stride *= extended_dims[i];
  }
}
#endif  // defined(HIFI4) || defined(HIFI5)

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  ANET_RUNTIME_DCHECK(context->AllocatePersistentBuffer != nullptr);
  void* op_data = context->AllocatePersistentBuffer(context, sizeof(OpData));
  return new (op_data) OpData();
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  OpData* data = static_cast<OpData*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kMaximumMinimumInputTensor1);
  ANET_RUNTIME_ENSURE(context, input1 != nullptr);
  AnetRuntimeTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kMaximumMinimumInputTensor2);
  ANET_RUNTIME_ENSURE(context, input2 != nullptr);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(
      node, kMaximumMinimumOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  const AnetRuntimeType output_type = output->type;
  const RuntimeShape input1_shape = GetTensorShape(input1);
  const RuntimeShape input2_shape = GetTensorShape(input2);
  const RuntimeShape output_shape = GetTensorShape(output);

  micro_context->DeallocateTempAnetRuntimeTensor(input1);
  micro_context->DeallocateTempAnetRuntimeTensor(input2);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  if (output_type != kAnetRuntimeInt8) {
    return kAnetRuntimeOk;
  }

  data->output_flat_size = output_shape.FlatSize();
  data->requires_broadcast = !(input1_shape == input2_shape);
  if (!data->requires_broadcast) {
    return kAnetRuntimeOk;
  }

  const int max_dims =
      std::max({input1_shape.DimensionsCount(), input2_shape.DimensionsCount(),
                output_shape.DimensionsCount()});
  ANET_RUNTIME_ENSURE(context, max_dims >= 1 && max_dims <= kMaxBroadcastDims);

  // RuntimeShape in ANET_MICRO_RUNTIME only supports up to kMaxSmallSize (6) dimensions, so
  // pad dimensions directly into OpData arrays rather than calling
  // RuntimeShape::ExtendedShape(8, ...).
  const int ndims = (max_dims <= 4) ? 4 : 8;
  data->broadcast_dims = ndims;
  ExtendDims(input1_shape, ndims, data->input1_dims);
  ExtendDims(input2_shape, ndims, data->input2_dims);
  ExtendDims(output_shape, ndims, data->output_extents);

  data->input1_matches_output =
      MatchesExtents(data->input1_dims, data->output_extents, ndims);
  data->input2_matches_output =
      MatchesExtents(data->input2_dims, data->output_extents, ndims);

#if defined(HIFI4) || defined(HIFI5)
  if (!data->input1_matches_output && !data->input2_matches_output) {
    ComputeBroadcastStrides(data->input1_dims, data->output_extents, ndims,
                            data->input1_strides);
    ComputeBroadcastStrides(data->input2_dims, data->output_extents, ndims,
                            data->input2_strides);
  }
#endif  // defined(HIFI4) || defined(HIFI5)

  return kAnetRuntimeOk;
}

template <typename OpType>
AnetRuntimeStatus HiFiEvalInt8(AnetRuntimeNode* node, const OpContext& op_context) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *static_cast<const OpData*>(node->user_data);

  const int8_t* input1_data =
      anet_runtime::micro::GetTensorData<int8_t>(op_context.input1);
  const int8_t* input2_data =
      anet_runtime::micro::GetTensorData<int8_t>(op_context.input2);
  int8_t* output_data = anet_runtime::micro::GetTensorData<int8_t>(op_context.output);

  int err = 0;
  if (!data.requires_broadcast) {
    err = ExecElemKernelInt8<OpType>(output_data, input1_data, input2_data,
                                     data.output_flat_size);
    if (err != 0) {
      return kAnetRuntimeError;
    }
    return kAnetRuntimeOk;
  }

  if (!data.input1_matches_output && data.input2_matches_output) {
    // Broadcast input1 into output_data buffer, then execute element-wise op.
    err = xa_nn_broadcast_8_8(output_data, data.output_extents, input1_data,
                              data.input1_dims, data.broadcast_dims);
    if (err != 0) {
      return kAnetRuntimeError;
    }

    err = ExecElemKernelInt8<OpType>(output_data, output_data, input2_data,
                                     data.output_flat_size);
    if (err != 0) {
      return kAnetRuntimeError;
    }
  } else if (data.input1_matches_output && !data.input2_matches_output) {
    // Broadcast input2 into output_data buffer, then execute element-wise op.
    err = xa_nn_broadcast_8_8(output_data, data.output_extents, input2_data,
                              data.input2_dims, data.broadcast_dims);
    if (err != 0) {
      return kAnetRuntimeError;
    }

    err = ExecElemKernelInt8<OpType>(output_data, input1_data, output_data,
                                     data.output_flat_size);
    if (err != 0) {
      return kAnetRuntimeError;
    }
  } else {
    // Both inputs need broadcast.
#if defined(HIFI4) || defined(HIFI5)
    if (data.broadcast_dims == 4) {
      if constexpr (std::is_same<OpType, MinimumOp>::value) {
        err = xa_nn_elm_min_4D_Bcast_8x8_8(output_data, data.output_extents,
                                           input1_data, data.input1_strides,
                                           input2_data, data.input2_strides);
      } else if constexpr (std::is_same<OpType, MaximumOp>::value) {
        err = xa_nn_elm_max_4D_Bcast_8x8_8(output_data, data.output_extents,
                                           input1_data, data.input1_strides,
                                           input2_data, data.input2_strides);
      } else {
        return kAnetRuntimeError;
      }
    } else if (data.broadcast_dims == 8) {
      if constexpr (std::is_same<OpType, MinimumOp>::value) {
        err = xa_nn_elm_min_8D_Bcast_8x8_8(output_data, data.output_extents,
                                           input1_data, data.input1_strides,
                                           input2_data, data.input2_strides);
      } else if constexpr (std::is_same<OpType, MaximumOp>::value) {
        err = xa_nn_elm_max_8D_Bcast_8x8_8(output_data, data.output_extents,
                                           input1_data, data.input1_strides,
                                           input2_data, data.input2_strides);
      } else {
        return kAnetRuntimeError;
      }
    } else {
      return kAnetRuntimeError;
    }
    if (err != 0) {
      return kAnetRuntimeError;
    }
#else
    reference_ops::MaximumMinimumBroadcastSlow(
        anet_runtime::micro::GetTensorShape(op_context.input1), input1_data,
        anet_runtime::micro::GetTensorShape(op_context.input2), input2_data,
        anet_runtime::micro::GetTensorShape(op_context.output), output_data,
        OpType::template op<int8_t>);
#endif  // defined(HIFI4) || defined(HIFI5)
  }

  return kAnetRuntimeOk;
}

#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)

template <typename OpType>
AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpContext op_context(context, node);

  switch (op_context.output->type) {
    case kAnetRuntimeFloat32:
      AnetRuntimeOperation<float, OpType>(context, node, op_context);
      break;
    case kAnetRuntimeInt8:
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
      return HiFiEvalInt8<OpType>(node, op_context);
#else
      AnetRuntimeOperation<int8_t, OpType>(context, node, op_context);
      break;
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
    case kAnetRuntimeInt16:
      AnetRuntimeOperation<int16_t, OpType>(context, node, op_context);
      break;
    case kAnetRuntimeInt32:
      AnetRuntimeOperation<int32_t, OpType>(context, node, op_context);
      break;
    case kAnetRuntimeInt64:
      AnetRuntimeOperation<int64_t, OpType>(context, node, op_context);
      break;
    default:
      MicroPrintf("Type %s (%d) is not supported by Maximum/Minimum.",
                  AnetRuntimeTypeGetName(op_context.output->type),
                  op_context.output->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_MAXIMUM() {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval<MaximumOp>);
#else
  return anet_runtime::micro::RegisterOp(nullptr, MaximumMinimumPrepare,
                                         Eval<MaximumOp>);
#endif
}

ANET_MICRO_RUNTIMERegistration Register_MINIMUM() {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval<MinimumOp>);
#else
  return anet_runtime::micro::RegisterOp(nullptr, MaximumMinimumPrepare,
                                         Eval<MinimumOp>);
#endif
}

}  // namespace micro
}  // namespace anet_runtime
