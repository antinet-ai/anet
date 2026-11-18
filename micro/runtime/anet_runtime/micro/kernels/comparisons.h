#ifndef ANET_RUNTIME_MICRO_KERNELS_COMPARISONS_H_
#define ANET_RUNTIME_MICRO_KERNELS_COMPARISONS_H_

#include <cstddef>

#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

inline constexpr int kComparisonsInputTensor1 = 0;
inline constexpr int kComparisonsInputTensor2 = 1;
inline constexpr int kComparisonsOutputTensor = 0;

struct OpDataComparisons {
  ComparisonParams params{};
  bool is_quantized = false;
};

void* ComparisonsInit(AnetRuntimeContext* context, const char* buffer,
                      size_t length);

AnetRuntimeStatus ComparisonsPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus EqualEvalReference(AnetRuntimeContext* context, AnetRuntimeNode* node);
AnetRuntimeStatus NotEqualEvalReference(AnetRuntimeContext* context, AnetRuntimeNode* node);
AnetRuntimeStatus GreaterEvalReference(AnetRuntimeContext* context, AnetRuntimeNode* node);
AnetRuntimeStatus GreaterEqualEvalReference(AnetRuntimeContext* context,
                                       AnetRuntimeNode* node);
AnetRuntimeStatus LessEvalReference(AnetRuntimeContext* context, AnetRuntimeNode* node);
AnetRuntimeStatus LessEqualEvalReference(AnetRuntimeContext* context, AnetRuntimeNode* node);

ANET_MICRO_RUNTIMERegistration Register_EQUAL();
ANET_MICRO_RUNTIMERegistration Register_NOT_EQUAL();
ANET_MICRO_RUNTIMERegistration Register_GREATER();
ANET_MICRO_RUNTIMERegistration Register_GREATER_EQUAL();
ANET_MICRO_RUNTIMERegistration Register_LESS();
ANET_MICRO_RUNTIMERegistration Register_LESS_EQUAL();

}  // namespace micro
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_COMPARISONS_H_
