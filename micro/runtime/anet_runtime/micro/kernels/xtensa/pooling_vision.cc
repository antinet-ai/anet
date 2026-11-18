#if defined(VISION_P6)

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/reference/pooling.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/pooling.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_pooling.h"

#define MAX_POOLING 0
#define AVG_POOLING 1

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus PoolingPrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                  uint8_t pool_type) {
  ANET_RUNTIME_ENSURE_STATUS(PoolingPrepare(context, node));
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  XtensaOpDataPooling* data =
      reinterpret_cast<XtensaOpDataPooling*>(node->user_data);
  const auto& params =
      *(reinterpret_cast<const AnetRuntimePoolParams*>(node->builtin_data));

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kPoolingOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kPoolingInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);

  if (input->type == kAnetRuntimeInt8) {
    uint32_t context_size = 0;
    uint32_t status = xiPoolGetMemReqd_Context(&context_size);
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

    status = xiPoolSetContext(
        data->p_context, data->context_size, input_dims[0], input_dims[1],
        input_dims[2], input_dims[3], output_dims[0], output_dims[1],
        output_dims[2], params.filter_width, params.filter_height,
        params.stride_width, params.stride_height,
        data->reference_op_data.padding.width,
        data->reference_op_data.padding.height, input->params.zero_point,
        output->params.zero_point, data->reference_op_data.activation_min,
        data->reference_op_data.activation_max, pool_type);
    if (status) {
      return kAnetRuntimeError;
    }
  }

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus AvgPoolingPrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return PoolingPrepareVision(context, node, AVG_POOLING);
}

AnetRuntimeStatus MaxPoolingPrepareVision(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return PoolingPrepareVision(context, node, MAX_POOLING);
}

AnetRuntimeStatus PoolEvalVision(AnetRuntimeContext* context, AnetRuntimeNode* node,
                            const AnetRuntimePoolParams& params,
                            const XtensaOpDataPooling& data,
                            const AnetRuntimeEvalTensor* input,
                            AnetRuntimeEvalTensor* output) {
  const uint32_t input_size = NumElements(input->dims);
  const uint32_t output_size = NumElements(output->dims);

  xiPool(data.p_context, data.context_size,
         const_cast<int8_t*>(anet_runtime::micro::GetTensorData<int8_t>(input)),
         input_size, anet_runtime::micro::GetTensorData<int8_t>(output), output_size);
  return kAnetRuntimeOk;
}
}  // namespace micro
}  // namespace anet_runtime

#endif  // VISIONP6
