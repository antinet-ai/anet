#ifndef SIGNAL_MICRO_KERNELS_RFFT_H_
#define SIGNAL_MICRO_KERNELS_RFFT_H_

#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
namespace anet_micro_runtime_signal {

ANET_MICRO_RUNTIMERegistration* Register_RFFT();
ANET_MICRO_RUNTIMERegistration* Register_RFFT_FLOAT();
ANET_MICRO_RUNTIMERegistration* Register_RFFT_INT16();
ANET_MICRO_RUNTIMERegistration* Register_RFFT_INT32();

}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_RFFT;
using micro::anet_micro_runtime_signal::Register_RFFT_FLOAT;
using micro::anet_micro_runtime_signal::Register_RFFT_INT16;
using micro::anet_micro_runtime_signal::Register_RFFT_INT32;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_MICRO_KERNELS_RFFT_H_
