#ifndef ANET_RUNTIME_MICRO_PYTHON_OPS_RESOLVER_H_
#define ANET_RUNTIME_MICRO_PYTHON_OPS_RESOLVER_H_

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"

namespace anet_runtime {

// PythonOpsResolver is used to register all the Ops for the ANET_MICRO_RUNTIME Python
// interpreter. This is ok since code size is not a concern from Python and
// the goal is to be able to run any model supported by ANET_MICRO_RUNTIME in a flexible way
class PythonOpsResolver : public MicroMutableOpResolver<200> {
 public:
  PythonOpsResolver();

 private:
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_PYTHON_OPS_RESOLVER_H_
