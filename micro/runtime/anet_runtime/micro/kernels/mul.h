#ifndef ANET_RUNTIME_MICRO_KERNELS_MUL_H_
#define ANET_RUNTIME_MICRO_KERNELS_MUL_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
extern const int kMulInput1Tensor;
extern const int kMulInput2Tensor;
extern const int kMulOutputTensor;

struct OpDataMul {
  int32_t input1_zero_point;
  int32_t input2_zero_point;

  int32_t output_activation_min;
  int32_t output_activation_max;
  int32_t output_zero_point;
  int32_t output_multiplier;
  int output_shift;

  float output_activation_min_f32;
  float output_activation_max_f32;
};

void* MulInit(AnetRuntimeContext* context, const char* buffer, size_t length);

AnetRuntimeStatus CalculateOpDataMul(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                AnetRuntimeMulParams* params, OpDataMul* data);

AnetRuntimeStatus MulPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus EvalMulQuantizedReference(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                       const OpDataMul* data,
                                       const AnetRuntimeEvalTensor* input1,
                                       const AnetRuntimeEvalTensor* input2,
                                       AnetRuntimeEvalTensor* output);

void EvalMulFloatReference(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           AnetRuntimeMulParams* params, const OpDataMul* data,
                           const AnetRuntimeEvalTensor* input1,
                           const AnetRuntimeEvalTensor* input2,
                           AnetRuntimeEvalTensor* output);

// Generic must define registration function.
ANET_MICRO_RUNTIMERegistration Register_MUL();

#if defined(CMSIS_NN)
ANET_MICRO_RUNTIMERegistration Register_MUL_INT8();
#else
// Fallback registration
inline ANET_MICRO_RUNTIMERegistration Register_MUL_INT8() { return Register_MUL(); }
#endif

}  // namespace micro
using micro::OpDataMul;
using micro::Register_MUL;
using micro::Register_MUL_INT8;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_MUL_H_
