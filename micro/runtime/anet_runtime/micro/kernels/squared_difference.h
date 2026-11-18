#ifndef ANET_RUNTIME_MICRO_KERNELS_SQUARED_DIFFERENCE_H_
#define ANET_RUNTIME_MICRO_KERNELS_SQUARED_DIFFERENCE_H_

#include <cstdint>

#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
inline constexpr int kSquaredDifferenceInputTensor1 = 0;
inline constexpr int kSquaredDifferenceInputTensor2 = 1;
inline constexpr int kSquaredDifferenceOutputTensor = 0;

struct OpDataSquaredDifference {
  bool requires_broadcast;
  ArithmeticParams arithmetic_params;
};

void* SquaredDifferenceInitReference(AnetRuntimeContext* context, const char* buffer,
                                     size_t length);

AnetRuntimeStatus SquaredDifferencePrepareReference(AnetRuntimeContext* context,
                                               AnetRuntimeNode* node);

template <typename T>
void EvalQuantizedSquaredDifferenceReference(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    const OpDataSquaredDifference* data, const AnetRuntimeEvalTensor* input1,
    const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output);

template <typename T>
void EvalSquaredDifferenceReference(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                    const OpDataSquaredDifference* data,
                                    const AnetRuntimeEvalTensor* input1,
                                    const AnetRuntimeEvalTensor* input2,
                                    AnetRuntimeEvalTensor* output);

// Generic must define registration function.
ANET_MICRO_RUNTIMERegistration Register_SQUARED_DIFFERENCE();

}  // namespace micro
using micro::OpDataSquaredDifference;
using micro::Register_SQUARED_DIFFERENCE;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_SQUARED_DIFFERENCE_H_
