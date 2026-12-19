#ifndef SIGNAL_MICRO_KERNELS_FFT_AUTO_SCALE_KERNEL_H_
#define SIGNAL_MICRO_KERNELS_FFT_AUTO_SCALE_KERNEL_H_

#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus FftAutoScalePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

}  // namespace micro
}  // namespace anet_runtime

#endif  // SIGNAL_MICRO_KERNELS_FFT_AUTO_SCALE_KERNEL_H_
