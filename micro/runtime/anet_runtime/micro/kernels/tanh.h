#ifndef ANET_RUNTIME_MICRO_KERNELS_TANH_H_
#define ANET_RUNTIME_MICRO_KERNELS_TANH_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

inline constexpr int kTanhInputTensor = 0;
inline constexpr int kTanhOutputTensor = 0;

struct OpDataTanh {
  int32_t input_zero_point;
  int32_t input_range_radius;
  int32_t input_multiplier;
  int input_left_shift;
};

AnetRuntimeStatus CalculateArithmeticOpDataTanh(AnetRuntimeContext* context,
                                           AnetRuntimeNode* node, OpDataTanh* data);

template <typename T>
void TanhEvalReference(const OpDataTanh& data, const AnetRuntimeEvalTensor* input,
                       AnetRuntimeEvalTensor* output);

}  // namespace micro
using micro::kTanhInputTensor;
using micro::kTanhOutputTensor;
using micro::OpDataTanh;
}  // namespace anet_runtime
#endif  // ANET_RUNTIME_MICRO_KERNELS_TANH_H_
