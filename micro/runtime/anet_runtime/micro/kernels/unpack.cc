#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;

template <typename T>
AnetRuntimeStatus UnpackImpl(AnetRuntimeContext* context, AnetRuntimeNode* node,
                        const AnetRuntimeEvalTensor* input, int output_count,
                        int axis) {
  const AnetRuntimeEvalTensor* output0 =
      anet_runtime::micro::GetEvalOutput(context, node, 0);
  const AnetRuntimeIntArray* input_dims = input->dims;
  const AnetRuntimeIntArray* output_dims = output0->dims;
  const int dimensions = input_dims->size;

  if (axis < 0) {
    axis += input->dims->size;
  }

  ANET_RUNTIME_DCHECK_LT(axis, dimensions);

  int outer_size = 1;
  for (int i = 0; i < axis; ++i) {
    outer_size *= input_dims->data[i];
  }
  int copy_size = 1;
  for (int i = axis + 1; i < dimensions; ++i) {
    copy_size *= input_dims->data[i];
  }
  int output_size = 1;
  for (int i = 0; i < output_dims->size; ++i) {
    output_size *= output_dims->data[i];
  }
  ANET_RUNTIME_DCHECK_EQ(output_size, copy_size * outer_size);

  const T* input_data = anet_runtime::micro::GetTensorData<T>(input);

  for (int i = 0; i < output_count; ++i) {
    AnetRuntimeEvalTensor* t = anet_runtime::micro::GetEvalOutput(context, node, i);
    T* output_data = anet_runtime::micro::GetTensorData<T>(t);
    for (int k = 0; k < outer_size; ++k) {
      T* output_ptr = output_data + copy_size * k;
      int loc = k * output_count * copy_size + i * copy_size;
      const T* input_ptr = input_data + loc;
      for (int j = 0; j < copy_size; ++j) output_ptr[j] = input_ptr[j];
    }
  }

  return kAnetRuntimeOk;
}

// Evaluation copies each slice of the input along the axis into its own
// output, each of the input's shape without the axis.
AnetRuntimeStatus UnpackPrepare(AnetRuntimeContext* context,
                                AnetRuntimeNode* node) {
  const auto* params =
      static_cast<const AnetRuntimeUnpackParams*>(node->builtin_data);
  ANET_RUNTIME_ENSURE(context, params != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE(context, params->num >= 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), params->num);
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  const int input_rank = NumDimensions(input);
  const int axis = params->axis < 0 ? params->axis + input_rank : params->axis;
  ANET_RUNTIME_ENSURE(context, axis >= 0 && axis < input_rank);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(input, axis), params->num);
  for (int i = 0; i < params->num; ++i) {
    AnetRuntimeTensor* output =
        micro_context->AllocateTempOutputTensor(node, i);
    ANET_RUNTIME_ENSURE(context, output != nullptr);
    ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, input->type);
    ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), input_rank - 1);
    for (int dimension = 0; dimension < input_rank - 1; ++dimension) {
      const int input_dimension = dimension < axis ? dimension : dimension + 1;
      ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(output, dimension),
                             SizeOfDimension(input, input_dimension));
    }
    micro_context->DeallocateTempAnetRuntimeTensor(output);
  }
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus UnpackEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  AnetRuntimeUnpackParams* data =
      reinterpret_cast<AnetRuntimeUnpackParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      return UnpackImpl<float>(context, node, input, data->num, data->axis);
    }
    case kAnetRuntimeInt32: {
      return UnpackImpl<int32_t>(context, node, input, data->num, data->axis);
    }
    case kAnetRuntimeInt16: {
      return UnpackImpl<int16_t>(context, node, input, data->num, data->axis);
    }
    case kAnetRuntimeInt8: {
      return UnpackImpl<int8_t>(context, node, input, data->num, data->axis);
    }
    default: {
      MicroPrintf("Type '%s' is not supported by unpack.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
    }
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_UNPACK() {
  return anet_runtime::micro::RegisterOp(nullptr, UnpackPrepare, UnpackEval);
}

}  // namespace micro
}  // namespace anet_runtime
