#include "anet_runtime/micro/kernels/internal/reference/dequantize.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/dequantize.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/quantize.h"
#include "anet_runtime/micro/kernels/internal/reference/requantize.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
void* DequantizeInit(AnetRuntimeContext* context, const char* buffer,
                     size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(DequantizeOpData));
}

AnetRuntimeStatus DequantizeEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  DequantizeOpData* data = static_cast<DequantizeOpData*>(node->user_data);

  const AnetRuntimeEvalTensor* input = anet_runtime::micro::GetEvalInput(context, node, 0);
  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, 0);

  // Output type ensured to be kAnetRuntimeFloat32 at the Prepare stage
  ANET_RUNTIME_DCHECK(output->type == kAnetRuntimeFloat32);

  switch (input->type) {
    case kAnetRuntimeInt8: {
#if HIFI_VFPU && (defined(HIFI5) || defined(HIFI4) || defined(HIFI3))
      int err;
      const int8_t* input_data_ptr;
      float* output_data_ptr;
      const int flat_size =
          MatchingFlatSize(anet_runtime::micro::GetTensorShape(input),
                           anet_runtime::micro::GetTensorShape(output));
      input_data_ptr = anet_runtime::micro::GetTensorData<int8_t>(input);
      output_data_ptr = anet_runtime::micro::GetTensorData<float>(output);

      err = xa_nn_elm_dequantize_asym8s_f32(
          output_data_ptr, input_data_ptr, data->quantization_params.zero_point,
          data->quantization_params.scale, flat_size);
      ANET_RUNTIME_ENSURE(context, (err == 0));
#else   //  HIFI_VFPU && (defined(HIFI5) || defined(HIFI4) || defined(HIFI3))
      reference_ops::Dequantize(data->quantization_params,
                                anet_runtime::micro::GetTensorShape(input),
                                anet_runtime::micro::GetTensorData<int8_t>(input),
                                anet_runtime::micro::GetTensorShape(output),
                                anet_runtime::micro::GetTensorData<float>(output));
#endif  //  HIFI_VFPU && (defined(HIFI5) || defined(HIFI4) || defined(HIFI3))
      break;
    }
    case kAnetRuntimeInt16: {
#if HIFI_VFPU && (defined(HIFI5) || defined(HIFI4) || defined(HIFI3))
      int err;
      const int16_t* input_data_ptr;
      float* output_data_ptr;
      const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
      const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
      const int flat_size = MatchingFlatSize(input_shape, output_shape);
      input_data_ptr = anet_runtime::micro::GetTensorData<int16_t>(input);
      output_data_ptr = anet_runtime::micro::GetTensorData<float>(output);
      err = xa_nn_elm_dequantize_asym16s_f32(
          output_data_ptr, input_data_ptr, data->quantization_params.zero_point,
          data->quantization_params.scale, flat_size);
      ANET_RUNTIME_ENSURE(context, (err == 0));
#else   // HIFI_VFPU && (defined(HIFI5) || defined(HIFI4) || defined(HIFI3))
      reference_ops::Dequantize(data->quantization_params,
                                anet_runtime::micro::GetTensorShape(input),
                                anet_runtime::micro::GetTensorData<int16_t>(input),
                                anet_runtime::micro::GetTensorShape(output),
                                anet_runtime::micro::GetTensorData<float>(output));
#endif  // HIFI_VFPU && (defined(HIFI5) || defined(HIFI4) || defined(HIFI3))
      break;
    }
    case kAnetRuntimeUInt8:
      reference_ops::Dequantize(data->quantization_params,
                                anet_runtime::micro::GetTensorShape(input),
                                anet_runtime::micro::GetTensorData<uint8_t>(input),
                                anet_runtime::micro::GetTensorShape(output),
                                anet_runtime::micro::GetTensorData<float>(output));
      break;
    default:
      MicroPrintf("Input %s, output %s not supported.",
                  AnetRuntimeTypeGetName(input->type),
                  AnetRuntimeTypeGetName(output->type));
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

ANET_MICRO_RUNTIMERegistration Register_DEQUANTIZE() {
  return anet_runtime::micro::RegisterOp(DequantizeInit, DequantizePrepare,
                                   DequantizeEval);
}

}  // namespace micro
}  // namespace anet_runtime
