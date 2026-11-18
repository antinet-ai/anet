#include "anet_runtime/micro/kernels/fully_connected.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/ceva/ceva_anet_micro_runtime_lib.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

// #define MCPS_MEASUREMENT
#ifdef MCPS_MEASUREMENT
#include "anet_runtime/micro/kernels/ceva/mcps_macros.h"
#endif

#if defined(CEVA_BX1) || defined(CEVA_SP500)
extern int32_t* CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH;
extern int32_t CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH_SIZE_VAL;
#endif  // CEVA platform

namespace anet_runtime {
namespace micro {
namespace {

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context,
                                           sizeof(OpDataFullyConnected));
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  auto* data = static_cast<OpDataFullyConnected*>(node->user_data);

  const auto params =
      static_cast<const AnetRuntimeFullyConnectedParams*>(node->builtin_data);

  const AnetRuntimeTensor* input =
      AllocateTempInputTensor(node, kFullyConnectedInputTensor);
  const AnetRuntimeTensor* filter =
      AllocateTempInputTensor(node, kFullyConnectedWeightsTensor);
  const AnetRuntimeTensor* bias =
      AllocateTempInputTensor(context, node, kFullyConnectedBiasTensor);
  AnetRuntimeTensor* output =
      AllocateTempOutputTensor(node, kFullyConnectedOutputTensor);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_MSG(context, input->type == filter->type,
                     "Hybrid models are not supported on Antinet micro runtime.");

  return CalculateOpDataFullyConnected(context, params->activation, input->type,
                                       input, filter, bias, output, data);
}

__attribute__((optnone)) AnetRuntimeStatus EvalQuantizedInt8CEVA(
    AnetRuntimeContext* context, AnetRuntimeNode* node, const OpDataFullyConnected& data,
    const AnetRuntimeEvalTensor* input, const AnetRuntimeEvalTensor* filter,
    const AnetRuntimeEvalTensor* bias, AnetRuntimeEvalTensor* output) {
  anet_runtime::micro::FullyConnectedParams op_params =
      FullyConnectedParamsQuantized(data);

  int input_shape_dimensions_count =
      anet_runtime::micro::GetTensorShape(input).DimensionsCount();
  int weights_shape_dimensions_count =
      anet_runtime::micro::GetTensorShape(filter).DimensionsCount();
  int* weights_shape_dims_data =
      const_cast<int*>(anet_runtime::micro::GetTensorShape(filter).DimsData());
  int bias_shape_dimensions_count =
      anet_runtime::micro::GetTensorShape(bias).DimensionsCount();
  int output_shape_dimensions_count =
      anet_runtime::micro::GetTensorShape(output).DimensionsCount();
  int* output_shape_dims_data =
      const_cast<int*>(anet_runtime::micro::GetTensorShape(output).DimsData());

  void* params = (void*)&op_params;
  int8_t* inputp =
      const_cast<int8_t*>(anet_runtime::micro::GetTensorData<int8_t>(input));
  int8_t* filterp =
      const_cast<int8_t*>(anet_runtime::micro::GetTensorData<int8_t>(filter));
  int32_t* biasp =
      const_cast<int32_t*>(anet_runtime::micro::GetTensorData<int32_t>(bias));
  int8_t* outputp =
      const_cast<int8_t*>(anet_runtime::micro::GetTensorData<int8_t>(output));

#ifdef MCPS_MEASUREMENT
  int batches = output_shape_dims_data[0];
  int output_depth =
      weights_shape_dims_data[weights_shape_dimensions_count - 2];
  int accum_depth = weights_shape_dims_data[weights_shape_dimensions_count - 1];
  MCPS_START_ONE;
#endif

  int sizeof_scratch_required = output_shape_dims_data[1];

  if (sizeof_scratch_required > CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH_SIZE_VAL) {
    MicroPrintf("Scratch size (%d) less that required (%d)",
                CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH_SIZE_VAL, sizeof_scratch_required);
    return kAnetRuntimeError;
  }

  CEVA_ANET_MICRO_RUNTIME_FullyConnected_int8(
      params, input_shape_dimensions_count, inputp,
      weights_shape_dimensions_count, weights_shape_dims_data, filterp,
      bias_shape_dimensions_count, biasp, output_shape_dimensions_count,
      output_shape_dims_data, outputp, CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH);
#ifdef MCPS_MEASUREMENT
  MCPS_STOP_ONE(
      "Test params:Call CEVA_ANET_MICRO_RUNTIME_FullyConnected_int8 inetrnal loop = %dx%dx%d",
      batches, output_depth, accum_depth);
#endif

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalFloatCEVA(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           AnetRuntimeFusedActivation activation,
                           const AnetRuntimeEvalTensor* input,
                           const AnetRuntimeEvalTensor* filter,
                           const AnetRuntimeEvalTensor* bias,
                           AnetRuntimeEvalTensor* output) {
  // float output_activation_min, output_activation_max;
  anet_runtime::micro::FullyConnectedParams op_params;
  CalculateActivationRange(activation, &op_params.float_activation_min,
                           &op_params.float_activation_max);

  // op_params.float_activation_min = output_activation_min;
  // op_params.float_activation_max = output_activation_max;

  int input_shape_dimensions_count =
      anet_runtime::micro::GetTensorShape(input).DimensionsCount();
  int weights_shape_dimensions_count =
      anet_runtime::micro::GetTensorShape(filter).DimensionsCount();
  int* weights_shape_dims_data =
      const_cast<int*>(anet_runtime::micro::GetTensorShape(filter).DimsData());
  int bias_shape_dimensions_count =
      anet_runtime::micro::GetTensorShape(bias).DimensionsCount();
  int output_shape_dimensions_count =
      anet_runtime::micro::GetTensorShape(output).DimensionsCount();
  int* output_shape_dims_data =
      const_cast<int*>(anet_runtime::micro::GetTensorShape(output).DimsData());

  void* params = (void*)&op_params;
  float* inputp =
      const_cast<float*>(anet_runtime::micro::GetTensorData<float>(input));
  float* filterp =
      const_cast<float*>(anet_runtime::micro::GetTensorData<float>(filter));
  float* biasp = const_cast<float*>(anet_runtime::micro::GetTensorData<float>(bias));
  float* outputp =
      const_cast<float*>(anet_runtime::micro::GetTensorData<float>(output));

#ifdef MCPS_MEASUREMENT
  int batches = 1;
  int i;
  for (i = 0; i < (output_shape_dimensions_count - 1); i++)
    batches *= output_shape_dims_data[i];

  int output_depth =
      weights_shape_dims_data[weights_shape_dimensions_count - 2];
  int accum_depth = weights_shape_dims_data[weights_shape_dimensions_count - 1];
  MCPS_START_ONE;
#endif
  CEVA_ANET_MICRO_RUNTIME_FullyConnected_Float32(
      params,
      input_shape_dimensions_count,  // GetTensorShape(input),
      inputp,
      weights_shape_dimensions_count,  // GetTensorShape(filter),
      weights_shape_dims_data, filterp,
      bias_shape_dimensions_count,  // GetTensorShape(bias),
      biasp,
      output_shape_dimensions_count,  // GetTensorShape(output),
      output_shape_dims_data, outputp);
#ifdef MCPS_MEASUREMENT
  MCPS_STOP_ONE(
      "Test params:Call CEVA_ANET_MICRO_RUNTIME_FullyConnected_Float32 inetrnal loop = "
      "%dx%dx%d",
      batches, output_depth, accum_depth);
#endif

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalCEVA(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  const auto* params =
      static_cast<const AnetRuntimeFullyConnectedParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataFullyConnected& data =
      *(static_cast<const OpDataFullyConnected*>(node->user_data));

  // Checks in Prepare ensure input, output and filter types are all the same.
  switch (input->type) {
    case kAnetRuntimeFloat32:
      return EvalFloatCEVA(context, node, params->activation, input, filter,
                           bias, output);
    case kAnetRuntimeInt8:
      return EvalQuantizedInt8CEVA(context, node, data, input, filter, bias,
                                   output);

    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}
AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(CEVA_BX1) || defined(CEVA_SP500)
  return EvalCEVA(context, node);
#else
  return EvalQuantizeReference(context, node);
#endif
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
