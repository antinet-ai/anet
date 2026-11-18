#ifndef ANET_RUNTIME_MICRO_KERNELS_REDUCE_H_
#define ANET_RUNTIME_MICRO_KERNELS_REDUCE_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

inline constexpr int kReduceInputTensor = 0;
inline constexpr int kReduceAxisTensor = 1;
inline constexpr int kReduceOutputTensor = 0;

struct OpDataReduce {
  int32_t multiplier;
  int shift;
  int scratch_accumulator_idx;
  int scratch_resolved_axis_idx;
  int scratch_input_iter_idx;
  int input_zp;
  float input_scale;
  int output_zp;
  float output_scale;
  int num_output_elements;
  int num_axis;
};

AnetRuntimeStatus PrepareMinMaxHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                 OpDataReduce* op_data);

AnetRuntimeStatus PrepareMeanOrSumHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                    OpDataReduce* op_data);

AnetRuntimeStatus PrepareAllHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                              OpDataReduce* op_data);

AnetRuntimeStatus EvalMaxHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           OpDataReduce* op_data);
AnetRuntimeStatus EvalMinHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           OpDataReduce* op_data);
AnetRuntimeStatus EvalMeanHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                            OpDataReduce* op_data);
AnetRuntimeStatus EvalSumHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           OpDataReduce* op_data);
AnetRuntimeStatus EvalAllHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           OpDataReduce* op_data);

ANET_MICRO_RUNTIMERegistration Register_MEAN();
ANET_MICRO_RUNTIMERegistration Register_REDUCE_MAX();
ANET_MICRO_RUNTIMERegistration Register_REDUCE_MIN();
ANET_MICRO_RUNTIMERegistration Register_SUM();
ANET_MICRO_RUNTIMERegistration Register_REDUCE_ALL();

}  // namespace micro
using micro::kReduceAxisTensor;
using micro::kReduceInputTensor;
using micro::kReduceOutputTensor;
using micro::OpDataReduce;
using micro::Register_MEAN;
using micro::Register_REDUCE_ALL;
using micro::Register_REDUCE_MAX;
using micro::Register_REDUCE_MIN;
using micro::Register_SUM;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_REDUCE_H_
