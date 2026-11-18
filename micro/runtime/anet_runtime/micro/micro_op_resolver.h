#ifndef ANET_RUNTIME_MICRO_MICRO_OP_RESOLVER_H_
#define ANET_RUNTIME_MICRO_MICRO_OP_RESOLVER_H_

#include "anet_runtime/micro/flatbuffer_conversions.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

// This is an interface for the OpResolver for AnetRuntimeMicro. The differences from
// the Antinet runtime OpResolver base class are to:
//  * explicitly remove support for Op versions
//  * allow for finer grained registration of the Builtin Ops to reduce code
//    size for AnetRuntimeMicro.
//
// We need an interface class instead of directly using MicroMutableOpResolver
// because MicroMutableOpResolver is a class template with the number of
// registered Ops as the template parameter.
class MicroOpResolver {
 public:
  // Returns the Op registration struct corresponding to the enum code from the
  // flatbuffer schema. Returns nullptr if the op is not found or if op ==
  // BuiltinOperator_CUSTOM.
  virtual const ANET_MICRO_RUNTIMERegistration* FindOp(BuiltinOperator op) const = 0;

  // Returns the Op registration struct corresponding to the custom operator by
  // name.
  virtual const ANET_MICRO_RUNTIMERegistration* FindOp(const char* op) const = 0;

  // Returns the operator specific parsing function for the OpData for a
  // BuiltinOperator (if registered), else nullptr.
  virtual AnetRuntimeBridgeBuiltinParseFunction GetOpDataParser(
      BuiltinOperator op) const = 0;

  virtual ~MicroOpResolver() {}
};

// Handles the logic for converting between an OperatorCode structure extracted
// from a flatbuffer and information about a registered operator
// implementation.
AnetRuntimeStatus GetRegistrationFromOpCode(const OperatorCode* opcode,
                                       const MicroOpResolver& op_resolver,
                                       const ANET_MICRO_RUNTIMERegistration** registration);

}  // namespace micro

using micro::GetRegistrationFromOpCode;
using micro::MicroOpResolver;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_OP_RESOLVER_H_
