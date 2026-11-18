#include "anet_runtime/micro/micro_mutable_op_resolver.h"

using PytorchOpsResolver = anet_runtime::MicroMutableOpResolver<128>;

AnetRuntimeStatus InitPytorchOpsResolver(PytorchOpsResolver& resolver);
