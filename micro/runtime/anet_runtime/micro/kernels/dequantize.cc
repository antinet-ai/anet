#include "anet_runtime/micro/kernels/internal/reference/dequantize.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/dequantize.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/quantize.h"
#include "anet_runtime/micro/kernels/internal/reference/requantize.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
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
    case kAnetRuntimeInt8:
      reference_ops::Dequantize(data->quantization_params,
                                anet_runtime::micro::GetTensorShape(input),
                                anet_runtime::micro::GetTensorData<int8_t>(input),
                                anet_runtime::micro::GetTensorShape(output),
                                anet_runtime::micro::GetTensorData<float>(output));
      break;
    case kAnetRuntimeInt16:
      reference_ops::Dequantize(data->quantization_params,
                                anet_runtime::micro::GetTensorShape(input),
                                anet_runtime::micro::GetTensorData<int16_t>(input),
                                anet_runtime::micro::GetTensorShape(output),
                                anet_runtime::micro::GetTensorData<float>(output));
      break;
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
