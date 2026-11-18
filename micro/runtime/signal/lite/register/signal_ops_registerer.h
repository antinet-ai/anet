#ifndef SIGNAL_LITE_REGISTER_SIGNAL_OPS_REGISTERER_H_
#define SIGNAL_LITE_REGISTER_SIGNAL_OPS_REGISTERER_H_

#include "anet_runtime/mutable_op_resolver.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
namespace lite {

extern "C" void SignalOpsRegisterer(::anet_runtime::MutableOpResolver* resolver);

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_LITE_REGISTER_SIGNAL_OPS_REGISTERER_H_
