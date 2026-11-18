#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/conv.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_conv.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
void* ConvInitXtensa(AnetRuntimeContext* context, const char* buffer,
                     size_t length) {
  void* data =
      context->AllocatePersistentBuffer(context, sizeof(XtensaConvOpData));
#if defined(VISION_P6)
  if (InitXtensaContext()) {
    return nullptr;
  }
#endif  // defined(VISION_P6)

  return data;
}

AnetRuntimeStatus ConvPrepareXtensa(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_OK(context, ConvPrepare(context, node));

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
  ANET_RUNTIME_ENSURE_OK(context, ConvPrepareHifi(context, node));
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)

#if defined(VISION_P6)
  ANET_RUNTIME_ENSURE_OK(context, ConvPrepareVision(context, node));
#endif  // defined(VISION_P6)

  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
