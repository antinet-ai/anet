#if defined(VISION_P6)

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/add.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_add.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus AddPrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  XtensaAddOpData* data = reinterpret_cast<XtensaAddOpData*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kAddOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kAddInputTensor1);
  ANET_RUNTIME_ENSURE(context, input1 != nullptr);
  AnetRuntimeTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kAddInputTensor2);
  ANET_RUNTIME_ENSURE(context, input2 != nullptr);

  uint32_t context_size = 0;
  uint32_t status = xiAddGetMemReqd_Context(&context_size);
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

  uint32_t input1_dims[4] = {1, 1, 1, 1};
  uint32_t input2_dims[4] = {1, 1, 1, 1};
  uint32_t output_dims[4] = {1, 1, 1, 1};
  for (int i = 0; i < NumDimensions(input1); i++) {
    input1_dims[i] =
        std::max(1, SizeOfDimension(input1, NumDimensions(input1) - 1 - i));
  }
  for (int i = 0; i < NumDimensions(input2); i++) {
    input2_dims[i] =
        std::max(1, SizeOfDimension(input2, NumDimensions(input2) - 1 - i));
  }
  for (int i = 0; i < NumDimensions(output); i++) {
    output_dims[i] =
        std::max(1, SizeOfDimension(output, NumDimensions(output) - 1 - i));
  }

  status = xiAddSetContext(
      data->p_context, data->context_size, input1_dims[0], input1_dims[1],
      input1_dims[2], input1_dims[3], input2_dims[0], input2_dims[1],
      input2_dims[2], input2_dims[3], output_dims[0], output_dims[1],
      output_dims[2], output_dims[3], input1->params.zero_point,
      input2->params.zero_point, output->params.zero_point,
      data->reference_op_data.input1_multiplier,
      data->reference_op_data.input2_multiplier,
      data->reference_op_data.output_multiplier,
      data->reference_op_data.input1_shift,
      data->reference_op_data.input2_shift,
      data->reference_op_data.output_shift,
      data->reference_op_data.output_activation_min,
      data->reference_op_data.output_activation_max);
  if (status) {
    return kAnetRuntimeError;
  }

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input1);
  micro_context->DeallocateTempAnetRuntimeTensor(input2);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus AddEvalQuantizedVision(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                    const AnetRuntimeAddParams& params,
                                    const XtensaAddOpData& data,
                                    const AnetRuntimeEvalTensor* input1,
                                    const AnetRuntimeEvalTensor* input2,
                                    AnetRuntimeEvalTensor* output) {
  const uint32_t input1_size = NumElements(input1->dims);
  const uint32_t input2_size = NumElements(input2->dims);
  const uint32_t output_size = NumElements(output->dims);

  xiAdd(data.p_context, data.context_size,
        const_cast<int8_t*>(anet_runtime::micro::GetTensorData<int8_t>(input1)),
        input1_size,
        const_cast<int8_t*>(anet_runtime::micro::GetTensorData<int8_t>(input2)),
        input2_size, anet_runtime::micro::GetTensorData<int8_t>(output), output_size);
  return kAnetRuntimeOk;
}
}  // namespace micro
}  // namespace anet_runtime
#endif  // defined(VISION_P6)
