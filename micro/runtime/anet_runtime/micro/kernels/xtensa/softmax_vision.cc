#if defined(VISION_P6)

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/softmax.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_softmax.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus SoftmaxPrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  XtensaSoftmaxOpData* data =
      reinterpret_cast<XtensaSoftmaxOpData*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kSoftmaxOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kSoftmaxInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);

  uint32_t context_size = 0;
  uint32_t status = xiSoftmaxGetMemReqd_Context(&context_size);
  ANET_RUNTIME_DCHECK(status == 0);
  if (context_size) {
    void* context_data =
        context->AllocatePersistentBuffer(context, context_size);
    if (context_data == nullptr) {
      return kAnetRuntimeError;
    }
    data->p_context = reinterpret_cast<uint8_t*>(context_data);
    data->context_size = context_size;
  }

  uint32_t input_dims[4] = {1, 1, 1, 1};
  uint32_t output_dims[4] = {1, 1, 1, 1};
  for (int i = 0; i < NumDimensions(input); i++) {
    input_dims[i] =
        std::max(1, SizeOfDimension(input, NumDimensions(input) - 1 - i));
  }
  for (int i = 0; i < NumDimensions(output); i++) {
    output_dims[i] =
        std::max(1, SizeOfDimension(output, NumDimensions(output) - 1 - i));
  }

  status = xiSoftmaxSetContext(
      data->p_context, data->context_size, input_dims[0], input_dims[1],
      input_dims[2], input_dims[3], data->params.input_multiplier,
      data->params.input_left_shift, data->params.diff_min);

  if (status) {
    return kAnetRuntimeError;
  }

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus SoftmaxEvalVision(AnetRuntimeContext* context, AnetRuntimeNode* node,
                               const XtensaSoftmaxOpData& data,
                               const AnetRuntimeEvalTensor* input,
                               AnetRuntimeEvalTensor* output) {
  const uint32_t input_size = NumElements(input->dims);
  const uint32_t output_size = NumElements(output->dims);

  xiSoftmax(data.p_context, data.context_size,
            const_cast<int8_t*>(anet_runtime::micro::GetTensorData<int8_t>(input)),
            input_size, anet_runtime::micro::GetTensorData<int8_t>(output),
            output_size);

  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
#endif  // defined(VISION_P6)
