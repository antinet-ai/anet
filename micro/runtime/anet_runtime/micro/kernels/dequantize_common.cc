#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/dequantize.h"
#include "anet_runtime/micro/kernels/internal/reference/dequantize.h"
#include "anet_runtime/micro/kernels/internal/reference/quantize.h"
#include "anet_runtime/micro/kernels/internal/reference/requantize.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus DequantizePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  DequantizeOpData* data = static_cast<DequantizeOpData*>(node->user_data);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  // TODO(b/140515557): Add cached dequant to improve hybrid model performance.
  AnetRuntimeTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE(context, input->type == kAnetRuntimeInt8 ||
                              input->type == kAnetRuntimeInt16 ||
                              input->type == kAnetRuntimeUInt8);
  ANET_RUNTIME_ENSURE(context, output->type == kAnetRuntimeFloat32);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckElementwiseOutputShape(context, input, output));

  data->quantization_params.zero_point = input->params.zero_point;
  data->quantization_params.scale = static_cast<double>(input->params.scale);
  data->output_zero_point = output->params.zero_point;

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
