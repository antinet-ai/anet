#include "anet_runtime/micro/kernels/internal/reference/softmax.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/ceva/ceva_common.h"
#include "anet_runtime/micro/kernels/ceva/ceva_anet_micro_runtime_lib.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/softmax.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

#ifdef MCPS_MEASUREMENT
#include "anet_runtime/micro/kernels/ceva/mcps_macros.h"
#endif

namespace anet_runtime {
namespace micro {
namespace {

// Takes a tensor and performs softmax along the last dimension.
void SoftmaxFloatCEVA(const AnetRuntimeEvalTensor* input, AnetRuntimeEvalTensor* output,
                      const SoftmaxParams& op_data) {
  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const float* input_data = anet_runtime::micro::GetTensorData<float>(input);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  float* output_data = anet_runtime::micro::GetTensorData<float>(output);

  const float beta = static_cast<float>(op_data.beta);
  const int trailing_dim = input_shape.DimensionsCount() - 1;
  const int outer_size =
      MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth =
      MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);
  int outer_size_mcps = outer_size;
  int depth_mcps = depth;

#ifdef MCPS_MEASUREMENT
  MCPS_START_ONE;
#endif
  for (int i = 0; i < outer_size; ++i) {
    CEVA_ANET_MICRO_RUNTIME_Softmax_Float32(&input_data[i * depth], &output_data[i * depth],
                              beta, depth);
  }
#ifdef MCPS_MEASUREMENT
  MCPS_STOP_ONE(
      "Test params:Call CEVA_ANET_MICRO_RUNTIME_Softmax_Float32 %d times, inetrnal loop = %d",
      outer_size_mcps, depth_mcps);
#endif
}

AnetRuntimeStatus SoftmaxQuantizedCEVA(AnetRuntimeContext* context,
                                  const AnetRuntimeEvalTensor* input,
                                  AnetRuntimeEvalTensor* output,
                                  const SoftmaxParams& op_data) {
  if (input->type == kAnetRuntimeInt8) {
    if (output->type == kAnetRuntimeInt16) {
      anet_runtime::micro::reference_ops::Softmax(
          op_data, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int8_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int16_t>(output));
    } else {
      const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
      const int8_t* input_data = anet_runtime::micro::GetTensorData<int8_t>(input);

      const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
      int8_t* output_data = anet_runtime::micro::GetTensorData<int8_t>(output);

      const int32_t input_beta_multiplier =
          static_cast<int32_t>(op_data.input_multiplier);
      const int32_t input_beta_left_shift =
          static_cast<int32_t>(op_data.input_left_shift);
      const int trailing_dim = input_shape.DimensionsCount() - 1;
      const int outer_size =
          MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
      const int depth =
          MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);
      int outer_size_mcps = outer_size;
      int depth_mcps = depth;

      if (depth > CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH_SIZE_VAL) {
        MicroPrintf("Scratch size (%d) less that required (%d)",
                    CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH_SIZE_VAL, depth);
        return kAnetRuntimeError;
      }

#ifdef MCPS_MEASUREMENT
      MCPS_START_ONE;
#endif
      for (int i = 0; i < outer_size; ++i) {
        CEVA_ANET_MICRO_RUNTIME_Softmax_Int8(&input_data[i * depth], &output_data[i * depth],
                               input_beta_multiplier, input_beta_left_shift,
                               depth, CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH);
      }
#ifdef MCPS_MEASUREMENT
      MCPS_STOP_ONE(
          "Test params:Call CEVA_ANET_MICRO_RUNTIME_Softmax_Int8 %d times, inetrnal loop = "
          "%d",
          outer_size_mcps, depth_mcps);
#endif
    }
  } else {
    anet_runtime::micro::reference_ops::SoftmaxInt16(
        op_data, anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int16_t>(input),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int16_t>(output));
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus SoftmaxEvalCEVA(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSoftmaxInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSoftmaxOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const SoftmaxParams& op_data =
      *static_cast<const SoftmaxParams*>(node->user_data);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      SoftmaxFloatCEVA(input, output, op_data);
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt8:
    case kAnetRuntimeInt16: {
      return SoftmaxQuantizedCEVA(context, input, output, op_data);
    }
    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(CEVA_BX1) || defined(CEVA_SP500)
  return SoftmaxEvalCEVA(context, node);
#else
  return SoftmaxEval(context, node);  // reference fallback
#endif
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SOFTMAX() {
  return anet_runtime::micro::RegisterOp(SoftmaxInit, SoftmaxPrepare, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
