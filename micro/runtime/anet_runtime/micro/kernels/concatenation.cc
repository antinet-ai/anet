#include "anet_runtime/micro/kernels/internal/reference/concatenation.h"

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kMaxInputNum = 10;  // Maximum number of input tensors
constexpr int kOutputTensor = 0;

struct OpData {
  ConcatenationParams params;

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  // scratch buffers for compressed tensors
  int scratch_indices[kMaxInputNum];

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
};

// Handles negative axis index, coerces to positive index value.
inline int CalculatePositiveAxis(int axis, const AnetRuntimeTensor* output_tensor) {
  if (axis >= 0) {
    return axis;
  } else {
    return NumDimensions(output_tensor) + axis;
  }
}

// The following functions are helpers to get tensor data in the format that the
// reference op implementation expects. They provide the same functionality as
// class VectorOfTensors and class VectorOfQuantizedTensors in Antinet runtime.

// Gets shapes from a list of tensors.
inline void GetAllInputTensorShapes(const AnetRuntimeContext* context,
                                    const AnetRuntimeNode* node,
                                    RuntimeShape all_shapes[kMaxInputNum]) {
  for (int i = 0; i < node->inputs->size; ++i) {
    const AnetRuntimeEvalTensor* t = anet_runtime::micro::GetEvalInput(context, node, i);
    RuntimeShape shape = anet_runtime::micro::GetTensorShape(t);
    all_shapes[i].ReplaceWith(shape.DimensionsCount(), shape.DimsData());
  }
}

// Get shape pointers from a list of shapes.
inline void GetShapesPointers(const RuntimeShape* shapes, size_t num,
                              const RuntimeShape* pointers[]) {
  for (size_t i = 0; i < num; ++i) {
    pointers[i] = &shapes[i];
  }
}

// Gets data pointers from a list of tensors.
template <typename T>
inline void GetAllInputTensorData(const AnetRuntimeContext* context,
                                  const AnetRuntimeNode* node,
                                  const T* all_data[kMaxInputNum]) {
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
  const OpData* data = static_cast<const OpData*>(node->user_data);
  MicroContext* micro_context = GetMicroContext(context);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  for (int i = 0; i < node->inputs->size; ++i) {
    const AnetRuntimeEvalTensor* t = anet_runtime::micro::GetEvalInput(context, node, i);
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    const CompressionTensorData* comp_td =
        micro_context->GetTensorCompressionData(node, i);
    all_data[i] = anet_runtime::micro::GetTensorData<T>(micro_context, t, comp_td,
                                                  data->scratch_indices[i]);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
    all_data[i] = anet_runtime::micro::GetTensorData<T>(t);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
  }
}

template <typename data_type>
void EvalUnquantized(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  // Collect the shapes and data pointer of input tensors
  RuntimeShape inputs_shape[kMaxInputNum];
  const RuntimeShape* inputs_shape_ptr[kMaxInputNum];
  const data_type* inputs_data[kMaxInputNum];
  ANET_RUNTIME_DCHECK(context != nullptr);
  ANET_RUNTIME_DCHECK(node != nullptr);
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData* data = static_cast<const OpData*>(node->user_data);
  GetAllInputTensorShapes(context, node, inputs_shape);
  GetShapesPointers(inputs_shape, node->inputs->size, inputs_shape_ptr);
  GetAllInputTensorData(context, node, inputs_data);

  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  reference_ops::Concatenation(data->params, inputs_shape_ptr, inputs_data,
                               anet_runtime::micro::GetTensorShape(output),
                               anet_runtime::micro::GetTensorData<data_type>(output));
}

void* ConcatenationInit(AnetRuntimeContext* context, const char* buffer,
                        size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus ConcatenationPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  // This function only checks the types. Additional shape validations are
  // performed in the reference implementation called during Eval().
  const AnetRuntimeConcatenationParams* params =
      reinterpret_cast<AnetRuntimeConcatenationParams*>(node->builtin_data);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input_tensor = micro_context->AllocateTempInputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, input_tensor != nullptr);
  AnetRuntimeType input_type = input_tensor->type;
  AnetRuntimeTensor* output_tensor =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output_tensor != nullptr);
  AnetRuntimeType output_type = output_tensor->type;

  micro_context->DeallocateTempAnetRuntimeTensor(input_tensor);

  // Check activation and input type
  ANET_RUNTIME_ENSURE_EQ(context, params->activation, kAnetRuntimeActNone);
  ANET_RUNTIME_ENSURE(context,
                 input_type == kAnetRuntimeFloat32 || input_type == kAnetRuntimeInt8 ||
                     input_type == kAnetRuntimeInt16 || input_type == kAnetRuntimeInt32 ||
                     input_type == kAnetRuntimeInt64 || input_type == kAnetRuntimeBool);

  // Output type must match input type
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output_type, input_type);

  // This implementation does not support large number of input tensors
  const int num_inputs = NumInputs(node);
  ANET_RUNTIME_ENSURE(context, num_inputs <= kMaxInputNum);

  // Calculate OpData.
  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
  OpData* data = static_cast<OpData*>(node->user_data);

  // Evaluation copies each input's slice along the axis into the output in
  // turn, so every input must match the output outside the axis and the axis
  // sizes must add up to the output's.
  const int output_rank = NumDimensions(output_tensor);
  const int axis = CalculatePositiveAxis(params->axis, output_tensor);
  ANET_RUNTIME_ENSURE(context, axis >= 0 && axis < output_rank);
  int64_t concatenated_axis_size = 0;

  // Shapes with dimensions > kMaxSmallSize are not yet supported with static
  // allocation.
  for (int i = 0; i < num_inputs; ++i) {
    AnetRuntimeTensor* input = micro_context->AllocateTempInputTensor(node, i);
    ANET_RUNTIME_ENSURE(context, input != nullptr);
    ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, input_type);
    int num_dimensions = NumDimensions(input);

    if (num_dimensions > RuntimeShape::kMaxSmallSize) {
      MicroPrintf(
          "Op Concatenation does not currently support num dimensions > %d "
          "Tensor has %d dimensions.",
          RuntimeShape::kMaxSmallSize, num_dimensions);
      return kAnetRuntimeError;
    }
    ANET_RUNTIME_ENSURE_EQ(context, num_dimensions, output_rank);
    for (int dimension = 0; dimension < output_rank; ++dimension) {
      if (dimension != axis) {
        ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(input, dimension),
                               SizeOfDimension(output_tensor, dimension));
      }
    }
    concatenated_axis_size += SizeOfDimension(input, axis);

    if (input_type == kAnetRuntimeInt8) {
      // Make sure there is no re-scaling needed for Int8 quantized kernel. This
      // is a restriction we introduced to Int8 kernels.
      ANET_RUNTIME_ENSURE_EQ(context, static_cast<double>(input->params.scale),
                        static_cast<double>(output_tensor->params.scale));
      ANET_RUNTIME_ENSURE_EQ(context, input->params.zero_point,
                        output_tensor->params.zero_point);
    } else if (input_type == kAnetRuntimeInt16) {
      // Make sure that all Int16 inputs have a null zero-point.
      ANET_RUNTIME_ENSURE_EQ(context, input->params.zero_point, 0);
    }

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

    // Compression scratch buffers.
    // These will only be allocated if the tensor is compressed.
    data->scratch_indices[i] =
        micro_context->AllocateDecompressionScratchBuffer(node, i);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

    micro_context->DeallocateTempAnetRuntimeTensor(input);
  }

  ANET_RUNTIME_ENSURE(
      context, concatenated_axis_size == SizeOfDimension(output_tensor, axis));

  if (input_type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_EQ(context, output_tensor->params.zero_point, 0);
  }

  switch (output_type) {  // Already know in/outtypes are same.
    case kAnetRuntimeBool:
    case kAnetRuntimeFloat32:
    case kAnetRuntimeInt8:
    case kAnetRuntimeInt16:
    case kAnetRuntimeInt32:
    case kAnetRuntimeInt64: {
      data->params.axis = CalculatePositiveAxis(params->axis, output_tensor);
      data->params.inputs_count = node->inputs->size;
      break;
    }
    default:
      MicroPrintf("Op Concatenation does not currently support type '%s'.",
                  AnetRuntimeTypeGetName(output_type));
      return kAnetRuntimeError;
  }

  micro_context->DeallocateTempAnetRuntimeTensor(output_tensor);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus ConcatenationEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* output_tensor =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output_tensor != nullptr);
  AnetRuntimeType output_type = output_tensor->type;

  switch (output_type) {  // Already know in/outtypes are same.
    case kAnetRuntimeFloat32:
      EvalUnquantized<float>(context, node);
      break;
    case kAnetRuntimeInt32:
      EvalUnquantized<int32_t>(context, node);
      break;
    case kAnetRuntimeInt8:
      EvalUnquantized<int8_t>(context, node);
      break;
    case kAnetRuntimeInt64:
      EvalUnquantized<int64_t>(context, node);
      break;
    case kAnetRuntimeInt16:
      EvalUnquantized<int16_t>(context, node);
      break;
    case kAnetRuntimeBool:
      EvalUnquantized<bool>(context, node);
      break;

    default:
      MicroPrintf("Op Concatenation does not currently support Type '%s'.",
                  AnetRuntimeTypeGetName(output_type));
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_CONCATENATION() {
  return anet_runtime::micro::RegisterOp(ConcatenationInit, ConcatenationPrepare,
                                   ConcatenationEval);
}

}  // namespace micro
}  // namespace anet_runtime
