#ifndef ANET_RUNTIME_MICRO_KERNELS_PAD_H_
#define ANET_RUNTIME_MICRO_KERNELS_PAD_H_

#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
struct OpData {
  PadParams params;
  int32_t output_zero_point;
};

void* PadInit(AnetRuntimeContext* context, const char* buffer, size_t length);
AnetRuntimeStatus PadPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

ANET_MICRO_RUNTIMERegistration Register_PAD();
ANET_MICRO_RUNTIMERegistration Register_PADV2();

#if defined(CMSIS_NN)
ANET_MICRO_RUNTIMERegistration Register_PAD_INT8();
#else
inline ANET_MICRO_RUNTIMERegistration Register_PAD_INT8() { return Register_PAD(); }
#endif

}  // namespace micro
using micro::OpData;
using micro::Register_PAD;
using micro::Register_PAD_INT8;
using micro::Register_PADV2;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_PAD_H_
