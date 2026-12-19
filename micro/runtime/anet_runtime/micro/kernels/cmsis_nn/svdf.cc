#include "anet_runtime/micro/kernels/svdf.h"

#include "arm_nnfunctions.h"
#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/activation_utils.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

struct CmsisNnOpDataSvdf {
  int32_t effective_scale_1_a;
  int32_t effective_scale_2_a;
  // b versions of each scale are kept at int since the numbers are just the
  // shift value - typically between [-32, 32].
  int effective_scale_1_b;
  int effective_scale_2_b;
  int scratch_tensor_index;
#if defined(KERNELS_OPTIMIZED_FOR_SIZE)
  int scratch_weight_tensor_index;
#endif
  int scratch_output_tensor_index;

  // Cached tensor zero point values for quantized operations.
  int input_zero_point;
  int output_zero_point;
  int activation_state_zero_point;
  int32_t* kernel_sums;
};

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(CmsisNnOpDataSvdf));
}

AnetRuntimeStatus CmsisNnPrepareSvdf(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  const auto* params = static_cast<const AnetRuntimeSVDFParams*>(node->builtin_data);

  MicroContext* micro_context = GetMicroContext(context);

  // Validate Tensor Inputs (dtype depends on quantization):
  // [0] = Input, {2, batch_size, input_size}
  // [1] = Weights Feature, {2, num_filters, input_size}
  // [2] = Weights Time, {2, num_filters, memory_size}
  // [3] = Bias (optional), {1, num_units}
  // [4] = Activation State (variable),
  //         {2, batch_size, memory_size * num_filters}
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kSvdfInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* weights_feature =
      micro_context->AllocateTempInputTensor(node, kSvdfWeightsFeatureTensor);
  ANET_RUNTIME_ENSURE(context, weights_feature != nullptr);
  AnetRuntimeTensor* weights_time =
      micro_context->AllocateTempInputTensor(node, kSvdfWeightsTimeTensor);
  ANET_RUNTIME_ENSURE(context, weights_time != nullptr);
  AnetRuntimeTensor* bias =
      micro_context->AllocateTempInputTensor(node, kSvdfBiasTensor);
  AnetRuntimeTensor* activation_state = micro_context->AllocateTempInputTensor(
      node, kSvdfInputActivationStateTensor);
  ANET_RUNTIME_ENSURE(context, activation_state != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(weights_feature), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(weights_time), 2);
  ANET_RUNTIME_ENSURE(context, params->rank >= 1);
  if (bias != nullptr) {
    ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(bias), 1);
  }

  // Define input constants based on input tensor definition above:
  const int rank = params->rank;
  const int input_size = input->dims->data[1];
  const int batch_size = input->dims->data[0];
  const int num_filters = weights_feature->dims->data[0];
  ANET_RUNTIME_ENSURE_EQ(context, num_filters % rank, 0);
  const int num_units = num_filters / rank;
  const int memory_size = weights_time->dims->data[1];

  // Validate Input Tensor:
  ANET_RUNTIME_ENSURE(context,
                 input->type == kAnetRuntimeFloat32 || input->type == kAnetRuntimeInt8);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 2);

  // Validate Tensor Output:
  // [0] = float/int8_t, {2, batch_size, num_units}
  ANET_RUNTIME_ENSURE_EQ(context, node->outputs->size, 1);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kSvdfOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 2);
  ANET_RUNTIME_ENSURE_EQ(context, output->dims->data[0], batch_size);
  ANET_RUNTIME_ENSURE_EQ(context, output->dims->data[1], num_units);

  // Validate Weights Feature Input Tensor:
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(weights_feature), 2);
  ANET_RUNTIME_ENSURE_EQ(context, weights_feature->dims->data[1], input_size);

  // Validate Weights Time Input Tensor:
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(weights_time), 2);
  ANET_RUNTIME_ENSURE_EQ(context, weights_time->dims->data[0], num_filters);
  ANET_RUNTIME_ENSURE_EQ(context, weights_time->dims->data[1], memory_size);

  // Validate Optional Bias Input Tensor:
  if (bias != nullptr) {
    ANET_RUNTIME_ENSURE_EQ(context, bias->dims->data[0], num_units);
  }

  // Validate Activation State Input Tensor:
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(activation_state), 2);
  ANET_RUNTIME_ENSURE_EQ(context, activation_state->dims->data[0], batch_size);
  ANET_RUNTIME_ENSURE_EQ(context, activation_state->dims->data[1],
                    memory_size * num_filters);
  // Since is_variable is not part of AnetRuntimeEvalTensor, check is_variable here.
  ANET_RUNTIME_ENSURE_EQ(context, activation_state->is_variable, true);

  ANET_RUNTIME_ENSURE_EQ(context, node->inputs->size, 5);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  CmsisNnOpDataSvdf* data = static_cast<CmsisNnOpDataSvdf*>(node->user_data);

  if (input->type == kAnetRuntimeInt8) {
    ANET_RUNTIME_ENSURE_EQ(context, weights_feature->type, kAnetRuntimeInt8);
    ANET_RUNTIME_ENSURE(context, (weights_time->type == kAnetRuntimeInt16) ||
                                (weights_time->type == kAnetRuntimeInt8));
    ANET_RUNTIME_ENSURE(context, (activation_state->type == kAnetRuntimeInt16) ||
                                (activation_state->type == kAnetRuntimeInt8));
    // Evaluation reads the time weights and the state as one element type.
    ANET_RUNTIME_ENSURE_TYPES_EQ(context, weights_time->type,
                                 activation_state->type);
    if (bias != nullptr) {
      ANET_RUNTIME_ENSURE_EQ(context, bias->type, kAnetRuntimeInt32);
    }

    ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeInt8);

    const double effective_scale_1 =
        static_cast<double>(input->params.scale) *
        static_cast<double>(weights_feature->params.scale) /
        static_cast<double>(activation_state->params.scale);
    const double effective_scale_2 =
        static_cast<double>(activation_state->params.scale) *
        static_cast<double>(weights_time->params.scale) /
        static_cast<double>(output->params.scale);

    // TODO(b/162018098): Use ANET_RUNTIME_ENSURE_NEAR when it is ready.
    // TODO(#1751): account for optional bias tensor
    ANET_RUNTIME_ENSURE(
        context,
        bias == nullptr ||
            std::abs(static_cast<double>(bias->params.scale) -
                     (static_cast<double>(activation_state->params.scale) *
                      static_cast<double>(weights_time->params.scale))) < 1e-5);

    ANET_RUNTIME_ENSURE_STATUS(
        QuantizeMultiplier(effective_scale_1, &(data->effective_scale_1_a),
                           &(data->effective_scale_1_b)));
    ANET_RUNTIME_ENSURE_STATUS(
        QuantizeMultiplier(effective_scale_2, &(data->effective_scale_2_a),
                           &(data->effective_scale_2_b)));

    data->input_zero_point = input->params.zero_point;
    data->output_zero_point = output->params.zero_point;
    data->activation_state_zero_point = activation_state->params.zero_point;

    const AnetRuntimeStatus scratch_status = context->RequestScratchBufferInArena(
        context, batch_size * num_filters * sizeof(int32_t),
        &(data->scratch_tensor_index));
    ANET_RUNTIME_ENSURE_OK(context, scratch_status);

    const AnetRuntimeStatus scratch_output_status =
        context->RequestScratchBufferInArena(
            context, batch_size * num_units * sizeof(int32_t),
            &(data->scratch_output_tensor_index));
    ANET_RUNTIME_ENSURE_OK(context, scratch_output_status);

    cmsis_nn_dims weights_feature_dims;
    weights_feature_dims.n = num_filters;
    weights_feature_dims.h = input_size;

    const int32_t buf_size = arm_svdf_s8_get_buffer_size(&weights_feature_dims);

    if (buf_size > 0) {
#if defined(KERNELS_OPTIMIZED_FOR_SPEED)
      ANET_RUNTIME_ENSURE(context, IsConstantTensor(weights_feature));
      data->kernel_sums = static_cast<int32_t*>(
          context->AllocatePersistentBuffer(context, buf_size));

      arm_vector_sum_s8(data->kernel_sums, input_size, num_filters,
                        GetTensorData<int8_t>(weights_feature),
                        -data->input_zero_point,
                        -data->activation_state_zero_point, nullptr);
#elif defined(KERNELS_OPTIMIZED_FOR_SIZE)
      const AnetRuntimeStatus scratch_kernel_status =
          context->RequestScratchBufferInArena(
              context, buf_size, &(data->scratch_weight_tensor_index));
      ANET_RUNTIME_ENSURE_OK(context, scratch_kernel_status);
#else
      MicroPrintf(
          "Either KERNELS_OPTIMIZED_FOR_SIZE or KERNELS_OPTIMIZED_FOR_SPEED "
          "must be defined");
      return kAnetRuntimeError;
#endif
    } else {
      // safety first!
      data->kernel_sums = nullptr;
#if defined(KERNELS_OPTIMIZED_FOR_SIZE)
      data->scratch_weight_tensor_index = -1;
#endif
    }

  } else {
    ANET_RUNTIME_ENSURE_EQ(context, weights_feature->type, kAnetRuntimeFloat32);
    ANET_RUNTIME_ENSURE_EQ(context, weights_time->type, kAnetRuntimeFloat32);
    ANET_RUNTIME_ENSURE_EQ(context, activation_state->type, kAnetRuntimeFloat32);
    if (bias != nullptr) {
      ANET_RUNTIME_ENSURE_EQ(context, bias->type, kAnetRuntimeFloat32);
    }
    ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeFloat32);

    const AnetRuntimeStatus scratch_status = context->RequestScratchBufferInArena(
        context, batch_size * num_filters * sizeof(float),
        &(data->scratch_tensor_index));
    ANET_RUNTIME_ENSURE_OK(context, scratch_status);
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(weights_feature);
  micro_context->DeallocateTempAnetRuntimeTensor(weights_time);
  micro_context->DeallocateTempAnetRuntimeTensor(activation_state);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  // TODO(#1751): account for optional bias tensor
  micro_context->DeallocateTempAnetRuntimeTensor(bias);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalIntegerSVDF(AnetRuntimeContext* context, AnetRuntimeNode* node,
                             const AnetRuntimeEvalTensor* input_tensor,
                             const AnetRuntimeEvalTensor* weights_feature_tensor,
                             const AnetRuntimeEvalTensor* weights_time_tensor,
                             const AnetRuntimeEvalTensor* bias_tensor,
                             const AnetRuntimeSVDFParams* params,
                             AnetRuntimeEvalTensor* activation_state_tensor,
                             AnetRuntimeEvalTensor* output_tensor,
                             const CmsisNnOpDataSvdf& data) {
  cmsis_nn_dims input_dims;
  input_dims.n = input_tensor->dims->data[0];
  input_dims.h = input_tensor->dims->data[1];

  cmsis_nn_dims weights_feature_dims;
  weights_feature_dims.n = weights_feature_tensor->dims->data[0];
  weights_feature_dims.h = weights_feature_tensor->dims->data[1];

  cmsis_nn_dims weights_time_dims;
  weights_time_dims.n = weights_time_tensor->dims->data[0];
  weights_time_dims.h = weights_time_tensor->dims->data[1];

  cmsis_nn_dims bias_dims;
  bias_dims.n = bias_tensor->dims->data[0];

  cmsis_nn_dims state_dims;
  state_dims.n = bias_tensor->dims->data[0];
  state_dims.h = bias_tensor->dims->data[1];

  cmsis_nn_dims output_dims;
  output_dims.n = output_tensor->dims->data[0];
  output_dims.h = output_tensor->dims->data[1];

  cmsis_nn_svdf_params svdf_params;
  svdf_params.rank = params->rank;
  svdf_params.input_offset = data.input_zero_point;
  svdf_params.output_offset = data.output_zero_point;

  svdf_params.input_activation.min = INT16_MIN;
  svdf_params.input_activation.max = INT16_MAX;

  svdf_params.output_activation.min = INT8_MIN;
  svdf_params.output_activation.max = INT8_MAX;

  cmsis_nn_per_tensor_quant_params in_quant_params;
  in_quant_params.multiplier = data.effective_scale_1_a;
  in_quant_params.shift = data.effective_scale_1_b;

  cmsis_nn_per_tensor_quant_params out_quant_params;
  out_quant_params.multiplier = data.effective_scale_2_a;
  out_quant_params.shift = data.effective_scale_2_b;

  ANET_RUNTIME_DCHECK(context != nullptr);

  cmsis_nn_context scratch_ctx;
  scratch_ctx.buf = static_cast<int32_t*>(
      context->GetScratchBuffer(context, data.scratch_tensor_index));

  cmsis_nn_context scratch_output_ctx;
  scratch_output_ctx.buf = static_cast<int32_t*>(
      context->GetScratchBuffer(context, data.scratch_output_tensor_index));

  int8_t* output_data = anet_runtime::micro::GetTensorData<int8_t>(output_tensor);

  switch (weights_time_tensor->type) {
    case kAnetRuntimeInt8: {
      cmsis_nn_context ctx;

#if defined(KERNELS_OPTIMIZED_FOR_SPEED)
      ctx.buf = data.kernel_sums;
#elif defined(KERNELS_OPTIMIZED_FOR_SIZE)
      ANET_RUNTIME_ENSURE(context, data.scratch_weight_tensor_index != -1);
      ctx.buf = static_cast<int32_t*>(
          context->GetScratchBuffer(context, data.scratch_weight_tensor_index));

      const int input_size = input_tensor->dims->data[1];
      const int num_filters = weights_feature_tensor->dims->data[0];

      arm_vector_sum_s8(
          static_cast<int32_t*>(ctx.buf), input_size, num_filters,
          anet_runtime::micro::GetTensorData<int8_t>(weights_feature_tensor),
          -data.input_zero_point, -data.activation_state_zero_point, nullptr);
#endif

      arm_svdf_s8(
          &ctx, &scratch_ctx, &scratch_output_ctx, &svdf_params,
          &in_quant_params, &out_quant_params, &input_dims,
          anet_runtime::micro::GetTensorData<int8_t>(input_tensor), &state_dims,
          anet_runtime::micro::GetTensorData<int8_t>(activation_state_tensor),
          &weights_feature_dims,
          anet_runtime::micro::GetTensorData<int8_t>(weights_feature_tensor),
          &weights_time_dims,
          anet_runtime::micro::GetTensorData<int8_t>(weights_time_tensor), &bias_dims,
          anet_runtime::micro::GetTensorData<int32_t>(bias_tensor), &output_dims,
          output_data);
      return kAnetRuntimeOk;
    }

    case kAnetRuntimeInt16: {
      arm_svdf_state_s16_s8(
          &scratch_ctx, &scratch_output_ctx, &svdf_params, &in_quant_params,
          &out_quant_params, &input_dims,
          anet_runtime::micro::GetTensorData<int8_t>(input_tensor), &state_dims,
          anet_runtime::micro::GetTensorData<int16_t>(activation_state_tensor),
          &weights_feature_dims,
          anet_runtime::micro::GetTensorData<int8_t>(weights_feature_tensor),
          &weights_time_dims,
          anet_runtime::micro::GetTensorData<int16_t>(weights_time_tensor),
          &bias_dims, anet_runtime::micro::GetTensorData<int32_t>(bias_tensor),
          &output_dims, output_data);
      return kAnetRuntimeOk;
    }

    default:
      MicroPrintf("Could not find matching function for type %s.",
                  AnetRuntimeTypeGetName(weights_time_tensor->type));
      return kAnetRuntimeError;
  }
}

AnetRuntimeStatus EvalSvdf(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<AnetRuntimeSVDFParams*>(node->builtin_data);
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const CmsisNnOpDataSvdf& data =
      *(static_cast<const CmsisNnOpDataSvdf*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfInputTensor);
  const AnetRuntimeEvalTensor* weights_feature =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfWeightsFeatureTensor);
  const AnetRuntimeEvalTensor* weights_time =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfWeightsTimeTensor);
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 5)
          ? anet_runtime::micro::GetEvalInput(context, node, kSvdfBiasTensor)
          : nullptr;
  AnetRuntimeEvalTensor* activation_state = anet_runtime::micro::GetMutableEvalInput(
      context, node, kSvdfInputActivationStateTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSvdfOutputTensor);

  switch (weights_time->type) {
    case kAnetRuntimeFloat32: {
      EvalFloatSvdfReference(
          context, node, input, weights_feature, weights_time, bias, params,
          data.scratch_tensor_index, activation_state, output);
      return kAnetRuntimeOk;
    }

    case kAnetRuntimeInt8:
    case kAnetRuntimeInt16: {
      return EvalIntegerSVDF(context, node, input, weights_feature,
                             weights_time, bias, params, activation_state,
                             output, data);
    }

    default:
      MicroPrintf("Type %s not currently supported.",
                  AnetRuntimeTypeGetName(weights_feature->type));
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalSvdfInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<AnetRuntimeSVDFParams*>(node->builtin_data);
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const CmsisNnOpDataSvdf& data =
      *(static_cast<const CmsisNnOpDataSvdf*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfInputTensor);
  const AnetRuntimeEvalTensor* weights_feature =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfWeightsFeatureTensor);
  const AnetRuntimeEvalTensor* weights_time =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfWeightsTimeTensor);
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 5)
          ? anet_runtime::micro::GetEvalInput(context, node, kSvdfBiasTensor)
          : nullptr;
  AnetRuntimeEvalTensor* activation_state = anet_runtime::micro::GetMutableEvalInput(
      context, node, kSvdfInputActivationStateTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSvdfOutputTensor);

  ANET_RUNTIME_DCHECK((weights_time->type == kAnetRuntimeInt8) ||
                (weights_time->type == kAnetRuntimeInt16));
  // Because of the TODO mentioned below, the int16 weight data type is not
  // split into a separate registration.
  // TODO(#523): remove 16-bit code when no longer needed.
  return EvalIntegerSVDF(context, node, input, weights_feature, weights_time,
                         bias, params, activation_state, output, data);
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SVDF() {
  return anet_runtime::micro::RegisterOp(Init, CmsisNnPrepareSvdf, EvalSvdf);
}

ANET_MICRO_RUNTIMERegistration Register_SVDF_INT8() {
  return anet_runtime::micro::RegisterOp(Init, CmsisNnPrepareSvdf, EvalSvdfInt8);
}

}  // namespace micro
}  // namespace anet_runtime
