#ifndef ANET_RUNTIME_MICRO_KERNELS_LOGISTIC_H_
#define ANET_RUNTIME_MICRO_KERNELS_LOGISTIC_H_

#include <cstddef>
#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

inline constexpr int kLogisticInputTensor = 0;
inline constexpr int kLogisticOutputTensor = 0;

struct OpDataLogistic {
  int32_t input_zero_point;
  int32_t input_range_radius;
  int32_t input_multiplier;
  int input_left_shift;
};

AnetRuntimeStatus CalculateArithmeticOpDataLogistic(AnetRuntimeContext* context,
                                               AnetRuntimeNode* node,
                                               OpDataLogistic* data);

void* LogisticInitReference(AnetRuntimeContext* context, const char* buffer,
                            size_t length);

AnetRuntimeStatus LogisticPrepareReference(AnetRuntimeContext* context, AnetRuntimeNode* node);

template <typename T>
void LogisticEvalReference(const OpDataLogistic& data,
                           const AnetRuntimeEvalTensor* input,
                           AnetRuntimeEvalTensor* output);

}  // namespace micro
using micro::kLogisticInputTensor;
using micro::kLogisticOutputTensor;
using micro::OpDataLogistic;
}  // namespace anet_runtime
#endif  // ANET_RUNTIME_MICRO_KERNELS_LOGISTIC_H_
