#ifndef ANET_RUNTIME_MICRO_KERNELS_SUB_H_
#define ANET_RUNTIME_MICRO_KERNELS_SUB_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
extern const int kSubInputTensor1;
extern const int kSubInputTensor2;
extern const int kSubOutputTensor;

struct OpDataSub {
  bool requires_broadcast;

  // These fields are used in both the general 8-bit -> 8bit quantized path,
  // and the special 16-bit -> 16bit quantized path
  int input1_shift;
  int input2_shift;
  int32_t output_activation_min;
  int32_t output_activation_max;

  // These fields are used only in the general 8-bit -> 8bit quantized path
  int32_t input1_multiplier;
  int32_t input2_multiplier;
  int32_t output_multiplier;
  int output_shift;
  int left_shift;
  int32_t input1_offset;
  int32_t input2_offset;
  int32_t output_offset;
};

AnetRuntimeStatus CalculateOpDataSub(AnetRuntimeContext* context, AnetRuntimeSubParams* params,
                                const AnetRuntimeTensor* input1,
                                const AnetRuntimeTensor* input2,
                                AnetRuntimeTensor* output, OpDataSub* data);

AnetRuntimeStatus SubPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

}  // namespace micro
using micro::OpDataSub;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_SUB_H_
