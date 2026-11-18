#include <cmath>
#include <cstring>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/reference/strided_slice.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/strided_slice.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

struct StridedSliceContext {
  StridedSliceContext(AnetRuntimeContext* context, AnetRuntimeNode* node) {
    params = reinterpret_cast<AnetRuntimeStridedSliceParams*>(node->builtin_data);
    micro_context = GetMicroContext(context);
    input =
        micro_context->AllocateTempInputTensor(node, kStridedSliceInputTensor);
    begin =
        micro_context->AllocateTempInputTensor(node, kStridedSliceBeginTensor);
    end = micro_context->AllocateTempInputTensor(node, kStridedSliceEndTensor);
    strides = micro_context->AllocateTempInputTensor(
        node, kStridedSliceStridesTensor);
    output = micro_context->AllocateTempOutputTensor(node,
                                                     kStridedSliceOutputTensor);
    dims = input != nullptr ? NumDimensions(input) : 0;
  }
  ~StridedSliceContext() {
    for (AnetRuntimeTensor* tensor : {input, begin, end, strides, output}) {
      if (tensor != nullptr) {
        micro_context->DeallocateTempAnetRuntimeTensor(tensor);
      }
    }
  }
  const AnetRuntimeStridedSliceParams* params;
  MicroContext* micro_context;
  AnetRuntimeTensor* input;
  AnetRuntimeTensor* begin;
  AnetRuntimeTensor* end;
  AnetRuntimeTensor* strides;
  AnetRuntimeTensor* output;
  int dims;
};

// This Op only supports 1-4D cases and since we use the reference 4D
// implementation, the 1-3D tensors are mapped to 4D.
const int kMaxDim = 4;

anet_runtime::micro::StridedSliceParams BuildStridedSliceParams(
    StridedSliceContext* op_context) {
  anet_runtime::micro::StridedSliceParams op_params{};
  op_params.start_indices_count = op_context->dims;
  op_params.stop_indices_count = op_context->dims;
  op_params.strides_count = op_context->dims;

  for (int i = 0; i < op_context->dims; ++i) {
    op_params.start_indices[i] = GetTensorData<int32_t>(op_context->begin)[i];
    op_params.stop_indices[i] = GetTensorData<int32_t>(op_context->end)[i];
    op_params.strides[i] = GetTensorData<int32_t>(op_context->strides)[i];
  }

  op_params.begin_mask = op_context->params->begin_mask;
  op_params.ellipsis_mask = 0;
  op_params.end_mask = op_context->params->end_mask;
  op_params.new_axis_mask = 0;
  op_params.shrink_axis_mask = op_context->params->shrink_axis_mask;
  return op_params;
}

// Processes the indexing tensors (begin, end and strides) to resize the
// output tensor. This function is callable from both Prepare() and Eval() as
// long as the caller ensures the indexing tensors are present.
AnetRuntimeStatus CheckOutputSize(AnetRuntimeContext* context,
                             StridedSliceContext* op_context) {
  using ::anet_runtime::micro::strided_slice::StartForAxis;
  using ::anet_runtime::micro::strided_slice::StopForAxis;
  AnetRuntimeIntArray* output_shape = op_context->output->dims;
  int shape_size = 0;
  auto op_params = BuildStridedSliceParams(op_context);
  auto input_shape = GetTensorShape(op_context->input);
  for (int idx = 0; idx < op_context->dims; ++idx) {
    int32_t stride = GetTensorData<int32_t>(op_context->strides)[idx];
    ANET_RUNTIME_ENSURE_MSG(context, stride != 0, "stride value has to be non-zero");
    int32_t begin = StartForAxis(op_params, input_shape, idx);
    int32_t end = StopForAxis(op_params, input_shape, idx, begin);

    // When shrinking an axis, the end position does not matter (and can be
    // incorrect when negative indexing is used, see Issue #19260). Always use
    // begin + 1 to generate a length 1 slice, since begin has
    // already been adjusted for negative indices by StartForAxis.
    const bool shrink_axis = op_context->params->shrink_axis_mask & (1 << idx);
    if (shrink_axis) {
      end = begin + 1;
    }

    // This is valid for both positive and negative strides
    int32_t dim_shape = std::ceil((end - begin) / static_cast<float>(stride));
    dim_shape = dim_shape < 0 ? 0 : dim_shape;
    if (!shrink_axis) {
      ANET_RUNTIME_ENSURE_EQ(context, output_shape->data[shape_size], dim_shape);
      shape_size++;
    }
  }
  ANET_RUNTIME_ENSURE_EQ(context, output_shape->size, shape_size);
  return kAnetRuntimeOk;
}

}  // namespace

void* StridedSliceInit(AnetRuntimeContext* context, const char* buffer,
                       size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(StridedSliceParams));
}

AnetRuntimeStatus StridedSlicePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  StridedSliceParams* op_params =
      static_cast<StridedSliceParams*>(node->user_data);
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 4);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  StridedSliceContext op_context(context, node);
  ANET_RUNTIME_ENSURE(context, op_context.params != nullptr);
  ANET_RUNTIME_ENSURE(context, op_context.input != nullptr);
  ANET_RUNTIME_ENSURE(context, op_context.begin != nullptr);
  ANET_RUNTIME_ENSURE(context, op_context.end != nullptr);
  ANET_RUNTIME_ENSURE(context, op_context.strides != nullptr);
  ANET_RUNTIME_ENSURE(context, op_context.output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, op_context.input->type,
                               op_context.output->type);
  // The parameters are read as one int32 per input dimension.
  for (const AnetRuntimeTensor* indices :
       {op_context.begin, op_context.end, op_context.strides}) {
    ANET_RUNTIME_ENSURE_TYPES_EQ(context, indices->type, kAnetRuntimeInt32);
    ANET_RUNTIME_ENSURE_EQ(context, NumElements(indices), op_context.dims);
  }
  ANET_RUNTIME_ENSURE_MSG(context, op_context.dims <= kMaxDim,
                     "input dim should not exceed 4");
  ANET_RUNTIME_ENSURE_MSG(context, IsConstantTensor(op_context.begin),
                     "Non-constant >begin< tensor is not supported");
  ANET_RUNTIME_ENSURE_MSG(context, IsConstantTensor(op_context.end),
                     "Non-constant >end< tensor is not supported");
  ANET_RUNTIME_ENSURE_MSG(context, IsConstantTensor(op_context.strides),
                     "Non-constant >strides< tensor is not supported");
  auto params = BuildStridedSliceParams(&op_context);
  memcpy(op_params, &params, sizeof(StridedSliceParams));
  return CheckOutputSize(context, &op_context);
}

}  // namespace micro
}  // namespace anet_runtime
