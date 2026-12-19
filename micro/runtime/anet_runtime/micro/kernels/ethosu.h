#ifndef ANET_RUNTIME_MICRO_KERNELS_ETHOSU_H_
#define ANET_RUNTIME_MICRO_KERNELS_ETHOSU_H_

#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
ANET_MICRO_RUNTIMERegistration* Register_ETHOSU();

const char* GetString_ETHOSU();

}  // namespace micro

using micro::GetString_ETHOSU;
using micro::Register_ETHOSU;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_ETHOSU_H_
