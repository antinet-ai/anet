#include "anet_runtime/micro/kernels/reshape.h"

#include <cstring>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_reshape.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

#if defined(VISION_P6)
void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  void* data =
      context->AllocatePersistentBuffer(context, sizeof(XtensaReshapeData));
  if (InitXtensaContext()) {
    return nullptr;
  }
  return data;
}
#endif  // defined(VISION_P6)

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_STATUS(PrepareReshapeReference(context, node));
#if defined(VISION_P6)
  {
    MicroContext* micro_context = GetMicroContext(context);
    AnetRuntimeTensor* input =
        micro_context->AllocateTempInputTensor(node, kReshapeInputTensor);
    // Vision P6 currently only supports up to 4D int8 input tensors
    if (NumDimensions(input) <= 4 && input->type == kAnetRuntimeInt8) {
      ANET_RUNTIME_ENSURE_OK(context, ReshapePrepareVision(context, node));
    }
    micro_context->DeallocateTempAnetRuntimeTensor(input);
  }
#endif  // VISION_P6
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kReshapeInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kReshapeOutputTensor);

  // TODO(b/162522304): storing input bytes in OpData increases some models
  // significantly, possibly due to alignment issues.
  size_t input_bytes = EvalTensorBytes(input);

  // Do nothing for in-place reshape.
  if (input->data.raw != output->data.raw) {
    // Otherwise perform reshape with copy.
#if defined(VISION_P6)
    // Vision P6 currently only supports upto 4D int8 input tensors
    if (input->dims->size <= 4 && input->type == kAnetRuntimeInt8) {
      XtensaReshapeData* op_data_xtensa =
          static_cast<XtensaReshapeData*>(node->user_data);
      ReshapeEvalVision(*op_data_xtensa, input, output);
    } else {
      memcpy(output->data.raw, input->data.raw, input_bytes);
    }
#else  // !defined(VISION_P6)
    memcpy(output->data.raw, input->data.raw, input_bytes);
#endif
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_RESHAPE() {
#if defined(VISION_P6)
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);
#else
  return anet_runtime::micro::RegisterOp(nullptr, Prepare, Eval);
#endif
}

}  // namespace micro
}  // namespace anet_runtime
