#if defined(VISION_P6)

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/reference/reduce.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/reshape.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_reshape.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
inline void OperandDims4D(uint32_t* dims, AnetRuntimeTensor* opnd) {
  for (int i = NumDimensions(opnd) - 1, j = 0; i >= 0; i--, j++) {
    dims[j] = SizeOfDimension(opnd, i);
  }
  return;
}

AnetRuntimeStatus ReshapePrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  XtensaReshapeData* data =
      reinterpret_cast<XtensaReshapeData*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kReshapeInputTensor);

  uint32_t inputRank = NumDimensions(input);
  uint32_t inputDims[4] = {1, 1, 1, 1};
  OperandDims4D(inputDims, input);
  uint32_t context_size = 0;
  uint32_t status = xiReshapeGetMemReqd_Context(&context_size);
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

  status = xiReshapeSetContext(data->p_context, data->context_size, inputDims,
                               inputRank);

  if (status) {
    return kAnetRuntimeError;
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  return kAnetRuntimeOk;
}
AnetRuntimeStatus ReshapeEvalVision(const XtensaReshapeData& data,
                               const AnetRuntimeEvalTensor* input,
                               AnetRuntimeEvalTensor* output) {
  const uint32_t input_size = NumElements(input->dims);
  const uint32_t output_size = NumElements(output->dims);

  xiReshape(data.p_context, data.context_size,
            const_cast<int8_t*>(anet_runtime::micro::GetTensorData<int8_t>(input)),
            input_size, anet_runtime::micro::GetTensorData<int8_t>(output),
            output_size);
  return kAnetRuntimeOk;
}
}  // namespace micro
}  // namespace anet_runtime
#endif  // defined(VISION_P6)
