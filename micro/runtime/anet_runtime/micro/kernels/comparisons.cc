#include "anet_runtime/micro/kernels/comparisons.h"

#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

ANET_MICRO_RUNTIMERegistration Register_EQUAL() {
  return anet_runtime::micro::RegisterOp(ComparisonsInit, ComparisonsPrepare,
                                   EqualEvalReference);
}

ANET_MICRO_RUNTIMERegistration Register_NOT_EQUAL() {
  return anet_runtime::micro::RegisterOp(ComparisonsInit, ComparisonsPrepare,
                                   NotEqualEvalReference);
}

ANET_MICRO_RUNTIMERegistration Register_GREATER() {
  return anet_runtime::micro::RegisterOp(ComparisonsInit, ComparisonsPrepare,
                                   GreaterEvalReference);
}

ANET_MICRO_RUNTIMERegistration Register_GREATER_EQUAL() {
  return anet_runtime::micro::RegisterOp(ComparisonsInit, ComparisonsPrepare,
                                   GreaterEqualEvalReference);
}

ANET_MICRO_RUNTIMERegistration Register_LESS() {
  return anet_runtime::micro::RegisterOp(ComparisonsInit, ComparisonsPrepare,
                                   LessEvalReference);
}

ANET_MICRO_RUNTIMERegistration Register_LESS_EQUAL() {
  return anet_runtime::micro::RegisterOp(ComparisonsInit, ComparisonsPrepare,
                                   LessEqualEvalReference);
}

}  // namespace micro
}  // namespace anet_runtime
