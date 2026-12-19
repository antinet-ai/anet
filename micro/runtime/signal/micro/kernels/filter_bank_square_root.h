#ifndef SIGNAL_MICRO_KERNELS_FILTER_BANK_SQUARE_ROOT_H_
#define SIGNAL_MICRO_KERNELS_FILTER_BANK_SQUARE_ROOT_H_

#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus FilterBankSquareRootPrepare(AnetRuntimeContext* context,
                                         AnetRuntimeNode* node);

}  // namespace micro
}  // namespace anet_runtime

#endif  // SIGNAL_MICRO_KERNELS_FILTER_BANK_SQUARE_ROOT_H_
