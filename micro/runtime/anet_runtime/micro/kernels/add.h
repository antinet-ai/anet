#ifndef ANET_RUNTIME_MICRO_KERNELS_ADD_H_
#define ANET_RUNTIME_MICRO_KERNELS_ADD_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
extern const int kAddInputTensor1;
extern const int kAddInputTensor2;
extern const int kAddOutputTensor;

struct OpDataAdd {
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

  // Used only for float evals:
  float output_activation_min_f32;
  float output_activation_max_f32;
};

AnetRuntimeStatus CalculateOpDataAdd(AnetRuntimeContext* context, AnetRuntimeAddParams* params,
                                const AnetRuntimeTensor* input1,
                                const AnetRuntimeTensor* input2,
                                AnetRuntimeTensor* output, OpDataAdd* data);

AnetRuntimeStatus AddPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

// Generic must define registration function.
ANET_MICRO_RUNTIMERegistration Register_ADD();

#if defined(CMSIS_NN)
ANET_MICRO_RUNTIMERegistration Register_ADD_INT8();

ANET_MICRO_RUNTIMERegistration Register_ADD_INT16();
#else
// Fallback registration
inline ANET_MICRO_RUNTIMERegistration Register_ADD_INT8() { return Register_ADD(); }

inline ANET_MICRO_RUNTIMERegistration Register_ADD_INT16() { return Register_ADD(); }
#endif

}  // namespace micro
using micro::AddPrepare;
using micro::CalculateOpDataAdd;
using micro::kAddInputTensor1;
using micro::kAddInputTensor2;
using micro::kAddOutputTensor;
using micro::OpDataAdd;
using micro::Register_ADD;
using micro::Register_ADD_INT16;
using micro::Register_ADD_INT8;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_ADD_H_
