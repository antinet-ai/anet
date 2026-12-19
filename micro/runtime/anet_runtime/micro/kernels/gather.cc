#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/kernels/internal/memory_copy.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kInputPositions = 1;
constexpr int kOutputTensor = 0;

template <typename InputT, typename CoordsT = int32_t>
AnetRuntimeStatus Gather(const AnetRuntimeGatherParams* params,
                    const AnetRuntimeEvalTensor* input,
                    const AnetRuntimeEvalTensor* coords, AnetRuntimeEvalTensor* output) {
  const InputT* input_data = anet_runtime::micro::GetTensorData<InputT>(input);
  const CoordsT* coords_data = anet_runtime::micro::GetTensorData<CoordsT>(coords);
  InputT* output_data = anet_runtime::micro::GetTensorData<InputT>(output);
  const AnetRuntimeIntArray* input_dims = input->dims;
  const int input_dims_size = input_dims->size;
  int axis = params->axis;
  if (axis < 0) {
    axis += input_dims_size;
  }
  ANET_RUNTIME_DCHECK_GE(axis, 0);
  ANET_RUNTIME_DCHECK_LT(axis, input_dims_size);

  int batch_dims = params->batch_dims;
  // batch_dims should be in range: [-rank(coords), rank(coords)].
  // Negative batch_dims is added with rank of coords.
  const AnetRuntimeIntArray* coords_dims = coords->dims;
  const int coords_dims_size = coords_dims->size;
  if (batch_dims < 0) {
    batch_dims += coords_dims_size;
  }
  ANET_RUNTIME_DCHECK_GE(batch_dims, 0);
  ANET_RUNTIME_DCHECK_LT(batch_dims, input_dims_size);
  ANET_RUNTIME_DCHECK_LE(batch_dims, coords_dims_size);
  ANET_RUNTIME_DCHECK_GE(axis, batch_dims);
  for (int i = 0; i < batch_dims; ++i) {
    ANET_RUNTIME_DCHECK_EQ(input_dims->data[i], coords_dims->data[i]);
  }

  const int axis_size = input_dims->data[axis];

  int batch_size = 1;
  for (int i = 0; i < batch_dims; ++i) {
    batch_size *= input_dims->data[i];
  }
  int outer_size = 1;
  for (int i = batch_dims; i < axis; ++i) {
    outer_size *= input_dims->data[i];
  }
  int inner_size = 1;
  for (int i = axis + 1; i < input_dims_size; ++i) {
    inner_size *= input_dims->data[i];
  }
  int coord_size = 1;
  for (int i = batch_dims; i < coords_dims_size; ++i) {
    coord_size *= coords_dims->data[i];
  }

  for (int batch = 0; batch < batch_size; ++batch) {
    for (int outer = 0; outer < outer_size; ++outer) {
      for (int coord = 0; coord < coord_size; ++coord) {
        const CoordsT coord_val = coords_data[batch * coord_size + coord];
        if (coord_val < 0 || coord_val >= axis_size) {
          return kAnetRuntimeError;
        }
        anet_runtime::micro::CopyBytes(output_data +
                        (((batch * outer_size) + outer) * coord_size + coord) *
                            inner_size,
                    input_data + (((batch * outer_size) + outer) * axis_size +
                                  coord_val) *
                                     inner_size,
                    sizeof(InputT) * inner_size);
      }
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus GatherPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  const auto* params =
      reinterpret_cast<const AnetRuntimeGatherParams*>(node->builtin_data);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* coords =
      micro_context->AllocateTempInputTensor(node, kInputPositions);
  ANET_RUNTIME_ENSURE(context, coords != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  switch (coords->type) {
    case kAnetRuntimeInt32:
      break;
    default:
      MicroPrintf("Positions of type '%s' are not supported by gather.",
                  AnetRuntimeTypeGetName(coords->type));
      return kAnetRuntimeError;
      break;
  }

  // Assign to output the input type.
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, input->type);

  // Check conditions for different types.
  switch (input->type) {
    case kAnetRuntimeFloat32:
    case kAnetRuntimeInt8:
      break;
    default:
      MicroPrintf("Type '%s' is not supported by gather.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
      break;
  }

  int axis = params->axis;
  if (axis < 0) {
    axis += NumDimensions(input);
  }
  ANET_RUNTIME_ENSURE(context, 0 <= axis && axis < NumDimensions(input));

  int batch_dims = params->batch_dims;
  // batch_dims should be in range: [-rank(coords), rank(coords)].
  // Negative batch_dims is added with rank of coords.
  if (batch_dims < 0) {
    batch_dims += NumDimensions(coords);
  }
  ANET_RUNTIME_ENSURE(context, batch_dims <= axis);
  ANET_RUNTIME_ENSURE(context, 0 <= batch_dims && batch_dims < NumDimensions(input));
  ANET_RUNTIME_ENSURE(context, batch_dims <= NumDimensions(coords));
  for (int i = 0; i < batch_dims; ++i) {
    ANET_RUNTIME_ENSURE_EQ(context, input->dims->data[i], coords->dims->data[i]);
  }

  // GATHER updates the output tensor dimensions, but AnetRuntimeTensor in the
  // MicroInterpreter is a temporary allocation. We must therefore relocate the
  // dims from the FlatBuffer to the persistent storage arena.
  int computed_dims[RuntimeShape::kMaxSmallSize * 2];
  const int computed_rank =
      NumDimensions(input) + NumDimensions(coords) - 1 - batch_dims;
  int output_index = 0;
  for (int i = 0; i < axis; ++i) {
    computed_dims[output_index++] = input->dims->data[i];
  }
  for (int i = batch_dims; i < coords->dims->size; ++i) {
    computed_dims[output_index++] = coords->dims->data[i];
  }
  for (int i = axis + 1; i < input->dims->size; ++i) {
    computed_dims[output_index++] = input->dims->data[i];
  }
  ANET_RUNTIME_ENSURE_STATUS(
      CheckComputedOutputShape(context, output, computed_rank, computed_dims));

  AnetRuntimeEvalTensor* output_eval =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  ANET_RUNTIME_ENSURE_OK(context,
                         anet_runtime::micro::CreateWritableTensorDimsWithCopy(
                             context, output, output_eval));
  AnetRuntimeIntArray* output_shape = output->dims;
  output_shape->size = computed_rank;
  for (int i = 0; i < computed_rank; ++i) {
    output_shape->data[i] = computed_dims[i];
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(coords);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus GatherEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const auto* params =
      reinterpret_cast<const AnetRuntimeGatherParams*>(node->builtin_data);
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* coords =
      anet_runtime::micro::GetEvalInput(context, node, kInputPositions);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  if (coords->type == kAnetRuntimeInt32) {
    switch (input->type) {
      case kAnetRuntimeFloat32:
        return Gather<float, int32_t>(params, input, coords, output);
        break;
      case kAnetRuntimeInt8:
        return Gather<int8_t, int32_t>(params, input, coords, output);
        break;
      default:
        MicroPrintf("Type '%s' is not supported by gather.",
                    AnetRuntimeTypeGetName(input->type));
        return kAnetRuntimeError;
        break;
    }
  }
  return kAnetRuntimeOk;
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_GATHER() {
  return anet_runtime::micro::RegisterOp(nullptr, GatherPrepare, GatherEval);
}

}  // namespace micro
}  // namespace anet_runtime
