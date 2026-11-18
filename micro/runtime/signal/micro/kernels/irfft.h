#ifndef SIGNAL_MICRO_KERNELS_IRFFT_H_
#define SIGNAL_MICRO_KERNELS_IRFFT_H_

#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
namespace anet_micro_runtime_signal {

ANET_MICRO_RUNTIMERegistration* Register_IRFFT();
ANET_MICRO_RUNTIMERegistration* Register_IRFFT_FLOAT();
ANET_MICRO_RUNTIMERegistration* Register_IRFFT_INT16();
ANET_MICRO_RUNTIMERegistration* Register_IRFFT_INT32();

}  // namespace anet_micro_runtime_signal

}  // namespace micro

namespace anet_micro_runtime_signal {
using micro::anet_micro_runtime_signal::Register_IRFFT;
using micro::anet_micro_runtime_signal::Register_IRFFT_FLOAT;
using micro::anet_micro_runtime_signal::Register_IRFFT_INT16;
using micro::anet_micro_runtime_signal::Register_IRFFT_INT32;
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_MICRO_KERNELS_IRFFT_H_
