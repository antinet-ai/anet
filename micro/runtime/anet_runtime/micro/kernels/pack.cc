#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kOutputTensor = 0;

template <typename T>
AnetRuntimeStatus PackImpl(AnetRuntimeContext* context, AnetRuntimeNode* node,
                      AnetRuntimeEvalTensor* output, int values_count, int axis) {
  const AnetRuntimeEvalTensor* input0 =
      anet_runtime::micro::GetEvalInput(context, node, 0);

  const int dimensions = output->dims->size;
  const AnetRuntimeIntArray* input_dims = input0->dims;
  const AnetRuntimeIntArray* output_dims = output->dims;

  if (axis < 0) {
    axis += dimensions;
  }

  int outer_size = 1;
  for (int i = 0; i < axis; ++i) {
    outer_size *= output_dims->data[i];
  }
  int copy_size = 1;
  for (int i = axis + 1; i < dimensions; ++i) {
    copy_size *= output_dims->data[i];
  }
  int input_size = 1;
  for (int i = 0; i < input_dims->size; ++i) {
    input_size *= input_dims->data[i];
  }
  ANET_RUNTIME_DCHECK_EQ(input_size, copy_size * outer_size);

  T* output_data = anet_runtime::micro::GetTensorData<T>(output);

  for (int i = 0; i < values_count; ++i) {
    const AnetRuntimeEvalTensor* t = anet_runtime::micro::GetEvalInput(context, node, i);
    const T* input_data = anet_runtime::micro::GetTensorData<T>(t);
    for (int k = 0; k < outer_size; ++k) {
      const T* input_ptr = input_data + copy_size * k;
      int loc = k * values_count * copy_size + i * copy_size;
      T* output_ptr = output_data + loc;
      for (int j = 0; j < copy_size; ++j) output_ptr[j] = input_ptr[j];
    }
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus PackEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimePackParams* data =
      reinterpret_cast<AnetRuntimePackParams*>(node->builtin_data);

  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  switch (output->type) {
    case kAnetRuntimeFloat32: {
      return PackImpl<float>(context, node, output, data->values_count,
                             data->axis);
    }
    case kAnetRuntimeInt8: {
      return PackImpl<int8_t>(context, node, output, data->values_count,
                              data->axis);
    }
    case kAnetRuntimeInt16: {
      return PackImpl<int16_t>(context, node, output, data->values_count,
                               data->axis);
    }
    case kAnetRuntimeInt32: {
      return PackImpl<int32_t>(context, node, output, data->values_count,
                               data->axis);
    }
    case kAnetRuntimeInt64: {
      return PackImpl<int64_t>(context, node, output, data->values_count,
                               data->axis);
    }
    default: {
      MicroPrintf("Type '%s' is not supported by pack.",
                  AnetRuntimeTypeGetName(output->type));
      return kAnetRuntimeError;
    }
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_PACK() {
  return anet_runtime::micro::RegisterOp(nullptr, nullptr, PackEval);
}

}  // namespace micro
}  // namespace anet_runtime
