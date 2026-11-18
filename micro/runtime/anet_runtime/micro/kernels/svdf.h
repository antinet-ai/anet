#ifndef ANET_RUNTIME_MICRO_KERNELS_SVDF_H_
#define ANET_RUNTIME_MICRO_KERNELS_SVDF_H_

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
struct OpDataSvdf {
  int32_t effective_scale_1_a;
  int32_t effective_scale_2_a;
  // b versions of each scale are kept at int since the numbers are just the
  // shift value - typically between [-32, 32].
  int effective_scale_1_b;
  int effective_scale_2_b;
  int scratch_tensor_index;
  int scratch_output_tensor_index;

  // Cached tensor zero point values for quantized operations.
  int input_zero_point;
  int output_zero_point;
  int activation_state_zero_point;
};

// Input tensors.
extern const int kSvdfInputTensor;
extern const int kSvdfWeightsFeatureTensor;
extern const int kSvdfWeightsTimeTensor;
extern const int kSvdfBiasTensor;
// This is a variable tensor, and will be modified by this op.
extern const int kSvdfInputActivationStateTensor;

// Output tensor.
extern const int kSvdfOutputTensor;

void EvalInt8SvdfReference(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           const AnetRuntimeEvalTensor* input_tensor,
                           const AnetRuntimeEvalTensor* weights_feature_tensor,
                           const AnetRuntimeEvalTensor* weights_time_tensor,
                           const AnetRuntimeEvalTensor* bias_tensor,
                           const AnetRuntimeSVDFParams* params,
                           AnetRuntimeEvalTensor* activation_state_tensor,
                           AnetRuntimeEvalTensor* output_tensor,
                           const OpDataSvdf& data);

// TODO(#523): remove 16-bit code when no longer needed.
void EvalInt16SvdfReference(AnetRuntimeContext* context, AnetRuntimeNode* node,
                            const AnetRuntimeEvalTensor* input_tensor,
                            const AnetRuntimeEvalTensor* weights_feature_tensor,
                            const AnetRuntimeEvalTensor* weights_time_tensor,
                            const AnetRuntimeEvalTensor* bias_tensor,
                            const AnetRuntimeSVDFParams* params,
                            AnetRuntimeEvalTensor* activation_state_tensor,
                            AnetRuntimeEvalTensor* output_tensor,
                            const OpDataSvdf& data);

void EvalFloatSvdfReference(
    AnetRuntimeContext* context, AnetRuntimeNode* node, const AnetRuntimeEvalTensor* input,
    const AnetRuntimeEvalTensor* weights_feature,
    const AnetRuntimeEvalTensor* weights_time, const AnetRuntimeEvalTensor* bias,
    const AnetRuntimeSVDFParams* params, int scratch_tensor_index,
    AnetRuntimeEvalTensor* activation_state, AnetRuntimeEvalTensor* output);

AnetRuntimeStatus PrepareSvdf(AnetRuntimeContext* context, AnetRuntimeNode* node);

// This is the most generic ANET_MICRO_RUNTIMERegistration. The actual supported types
// may still be target dependent. The only requirement is that every
// implementation (reference or optimized) must define this function.
ANET_MICRO_RUNTIMERegistration Register_SVDF();

#if defined(HEXAGON) || defined(CMSIS_NN) || defined(XTENSA)

ANET_MICRO_RUNTIMERegistration Register_SVDF_INT8();

#else
// Note that while this block gets used for both reference and optimized kernels
// that do not have any specialized implementations, the only goal here is to
// define fallback implementation that allow reference kernels to still be used
// from applications that call a more specific kernel variant.

inline ANET_MICRO_RUNTIMERegistration Register_SVDF_INT8() { return Register_SVDF(); }

#endif

}  // namespace micro
extern const int kSvdfInputTensor;
extern const int kSvdfWeightsFeatureTensor;
extern const int kSvdfWeightsTimeTensor;
extern const int kSvdfBiasTensor;
extern const int kSvdfInputActivationStateTensor;
extern const int kSvdfOutputTensor;

using micro::OpDataSvdf;
using micro::Register_SVDF;
using micro::Register_SVDF_INT8;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_SVDF_H_
