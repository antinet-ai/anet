#ifndef ANET_MICRO_OPERATORS_H
#define ANET_MICRO_OPERATORS_H

#include "anet_runtime/micro/micro_mutable_op_resolver.h"

namespace anet_micro {

// Room for every operator RegisterOperators adds (119 today) with a margin for a runtime update.
constexpr unsigned int kOperatorCapacity = 128;

using OperatorResolver = anet_runtime::MicroMutableOpResolver<kOperatorCapacity>;

// Adds every operator the runtime provides; false when any registration is refused.
bool RegisterOperators(OperatorResolver& resolver);

}  // namespace anet_micro

#endif
