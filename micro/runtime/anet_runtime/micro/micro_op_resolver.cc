#include "anet_runtime/micro/micro_op_resolver.h"

#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {

AnetRuntimeStatus GetRegistrationFromOpCode(const OperatorCode* opcode,
                                       const MicroOpResolver& op_resolver,
                                       const ANET_MICRO_RUNTIMERegistration** registration) {
  AnetRuntimeStatus status = kAnetRuntimeOk;
  *registration = nullptr;
  auto builtin_code = micro::GetBuiltinCode(opcode);

  if (builtin_code > BuiltinOperator_MAX) {
    MicroPrintf("Op builtin_code out of range: %d.", builtin_code);
    status = kAnetRuntimeError;
  } else if (builtin_code != BuiltinOperator_CUSTOM) {
    *registration = op_resolver.FindOp(builtin_code);
    if (*registration == nullptr) {
      MicroPrintf("Didn't find op for builtin opcode '%s'",
                  EnumNameBuiltinOperator(builtin_code));
      status = kAnetRuntimeError;
    }
  } else if (!opcode->custom_code()) {
    MicroPrintf("Operator with CUSTOM builtin_code has no custom_code.\n");
    status = kAnetRuntimeError;
  } else {
    const char* name = opcode->custom_code()->c_str();
    *registration = op_resolver.FindOp(name);
    if (*registration == nullptr) {
      // Do not report error for unresolved custom op, we do the final check
      // while preparing ops.
      status = kAnetRuntimeError;
    }
  }
  return status;
}
}  // namespace micro
}  // namespace anet_runtime
