#include "anet_runtime/micro/kernels/quantize.h"

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

void* InitQuantizeReference(AnetRuntimeContext* context, const char* buffer,
                            size_t length) {
  return context->AllocatePersistentBuffer(context,
                                           sizeof(OpDataQuantizeReference));
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_QUANTIZE() {
  return anet_runtime::micro::RegisterOp(
      InitQuantizeReference, PrepareQuantizeReference, EvalQuantizeReference);
}

}  // namespace micro
}  // namespace anet_runtime
