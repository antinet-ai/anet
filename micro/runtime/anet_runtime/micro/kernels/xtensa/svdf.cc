#include "anet_runtime/micro/kernels/svdf.h"

#include <cmath>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/activation_utils.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_svdf.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)

AnetRuntimeStatus EvalIntegerSvdfHifi(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                 const AnetRuntimeEvalTensor* input_tensor,
                                 const AnetRuntimeEvalTensor* weights_feature_tensor,
                                 const AnetRuntimeEvalTensor* weights_time_tensor,
                                 const AnetRuntimeEvalTensor* bias_tensor,
                                 const AnetRuntimeSVDFParams* params,
                                 AnetRuntimeEvalTensor* activation_state_tensor,
                                 AnetRuntimeEvalTensor* output_tensor,
                                 const OpDataSvdf& data) {
  const int n_rank = params->rank;
  const int n_batch = input_tensor->dims->data[0];
  const int n_input = input_tensor->dims->data[1];
  const int n_filter = weights_feature_tensor->dims->data[0];
  const int n_unit = n_filter / n_rank;
  const int n_memory = weights_time_tensor->dims->data[1];

  ANET_RUNTIME_DCHECK(context != nullptr);

  // Shift states.
  int16_t* const state_ptr =
      anet_runtime::micro::GetTensorData<int16_t>(activation_state_tensor);

  // Left shift the activation_state.
  int num_bytes = sizeof(*state_ptr) * (n_batch * n_filter * n_memory - 1);
#if defined(HIFI5)
  memcpy(state_ptr, state_ptr + 1, num_bytes);
#else
  xa_nn_memmove_16(state_ptr, state_ptr + 1, (num_bytes >> 1));
#endif  // defined(HIFI5)

  // Note: no need to clear the latest activation, matmul is not accumulative.

  // Feature matmul.
  const int8_t* input = anet_runtime::micro::GetTensorData<int8_t>(input_tensor);
  const int8_t* weight_feature =
      anet_runtime::micro::GetTensorData<int8_t>(weights_feature_tensor);
  int16_t* result_in_batch = state_ptr + (n_memory - 1);

  for (int b = 0; b < n_batch; b++) {
    ANET_RUNTIME_ENSURE_EQ(context,
                      xa_nn_matXvec_out_stride_sym8sxasym8s_16(
                          &result_in_batch[b * n_filter * n_memory],
                          weight_feature, &input[b * n_input], NULL, n_filter,
                          n_input, n_input, n_memory, -data.input_zero_point,
                          (data.effective_scale_1_a), data.effective_scale_1_b),
                      0);
  }

  // Time weights dot product + activation
  for (int b = 0; b < n_batch; ++b) {
    const int16_t* vector1_ptr =
        anet_runtime::micro::GetTensorData<int16_t>(weights_time_tensor);
    const int16_t* vector2_ptr =
        anet_runtime::micro::GetTensorData<int16_t>(activation_state_tensor) +
        b * n_memory * n_filter;
    // TODO(#1751): account for optional bias tensor
    const int32_t* bias_ptr =
        anet_runtime::micro::GetTensorData<int32_t>(bias_tensor);
    int8_t* output_ptr =
        anet_runtime::micro::GetTensorData<int8_t>(output_tensor) + b * n_unit;

    // TODO(#1751): account for optional bias tensor
    ANET_RUNTIME_ENSURE_EQ(
        context,
        xa_nn_dot_prod_16x16_asym8s(
            output_ptr, vector1_ptr, vector2_ptr, bias_ptr, n_memory * n_rank,
            (data.effective_scale_2_a), data.effective_scale_2_b,
            data.output_zero_point, n_unit),
        0);
  }
  return kAnetRuntimeOk;
}
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  ANET_RUNTIME_DCHECK(context != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpDataSvdf));
}

AnetRuntimeStatus PrepareInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFIMINI) || defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  const auto* params = static_cast<const AnetRuntimeSVDFParams*>(node->builtin_data);

  // Validate Tensor Inputs (dtype depends on quantization):
  // [0] = Input, {2, batch_size, input_size}
  // [1] = Weights Feature, {2, num_filters, input_size}
  // [2] = Weights Time, {2, num_filters, memory_size}
  // [3] = Bias (optional), {1, num_units}
  // [4] = Activation State (variable),
  //         {2, batch_size, memory_size * num_filters}
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kSvdfInputTensor);
  AnetRuntimeTensor* weights_feature =
      micro_context->AllocateTempInputTensor(node, kSvdfWeightsFeatureTensor);
  AnetRuntimeTensor* weights_time =
      micro_context->AllocateTempInputTensor(node, kSvdfWeightsTimeTensor);
  AnetRuntimeTensor* bias =
      micro_context->AllocateTempInputTensor(node, kSvdfBiasTensor);
  AnetRuntimeTensor* activation_state = micro_context->AllocateTempInputTensor(
      node, kSvdfInputActivationStateTensor);

  // Define input constants based on input tensor definition above:
  const int rank = params->rank;
  const int input_size = input->dims->data[1];
  const int batch_size = input->dims->data[0];

#if defined(HIFIMINI)
  // Ensure the input size is a multiple of two.  This is necessary since
  // optimized kernels access the memory in chunks of two, and all accesses
  // must be aligned to 16 bits.
  // TODO(b/153202598): Remove when padding is allowed in Antinet runtime tensors.
  ANET_RUNTIME_ENSURE_EQ(context, input_size % 2, 0);
#endif  // defined(HIFIMINI)

  const int num_filters = weights_feature->dims->data[0];
  ANET_RUNTIME_ENSURE_EQ(context, num_filters % rank, 0);
  const int num_units = num_filters / rank;
  const int memory_size = weights_time->dims->data[1];

  // Validate Input Tensor:
  ANET_RUNTIME_ENSURE(context, input->type == kAnetRuntimeInt8);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 2);

  // Validate Tensor Output:
  // [0] = float/int8_t, {2, batch_size, num_units}
  ANET_RUNTIME_ENSURE_EQ(context, node->outputs->size, 1);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kSvdfOutputTensor);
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
    ANET_RUNTIME_ENSURE_EQ(context, bias->type, kAnetRuntimeInt32);
  }

  // Validate Activation State Input Tensor:
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(activation_state), 2);
  ANET_RUNTIME_ENSURE_EQ(context, activation_state->dims->data[0], batch_size);
  ANET_RUNTIME_ENSURE_EQ(context, activation_state->dims->data[1],
                    memory_size * num_filters);

  ANET_RUNTIME_ENSURE_EQ(context, node->inputs->size, 5);
  ANET_RUNTIME_ENSURE_EQ(context, weights_feature->type, kAnetRuntimeInt8);
  ANET_RUNTIME_ENSURE_EQ(context, weights_time->type, kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE_EQ(context, activation_state->type, kAnetRuntimeInt16);

  // Validate output tensor:
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeInt8);

  const double effective_scale_1 =
      static_cast<double>(input->params.scale) *
      static_cast<double>(weights_feature->params.scale) /
      static_cast<double>(activation_state->params.scale);
  const double effective_scale_2 =
      static_cast<double>(activation_state->params.scale) *
      static_cast<double>(weights_time->params.scale) /
      static_cast<double>(output->params.scale);

  // TODO(#1751): account for optional bias tensor
  ANET_RUNTIME_ENSURE_NEAR(context, static_cast<double>(bias->params.scale),
                      (static_cast<double>(activation_state->params.scale) *
                       static_cast<double>(weights_time->params.scale)),
                      1e-5);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  OpDataSvdf* data = static_cast<OpDataSvdf*>(node->user_data);

#if defined(HIFIMINI)
  ANET_RUNTIME_ENSURE_STATUS(
      QuantizeMultiplierForInt24(effective_scale_1, &data->effective_scale_1_a,
                                 &data->effective_scale_1_b));
  ANET_RUNTIME_ENSURE_STATUS(
      QuantizeMultiplierForInt24(effective_scale_2, &data->effective_scale_2_a,
                                 &data->effective_scale_2_b));
#else
  ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(effective_scale_1,
                                                &(data->effective_scale_1_a),
                                                &(data->effective_scale_1_b)));
  ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(effective_scale_2,
                                                &(data->effective_scale_2_a),
                                                &(data->effective_scale_2_b)));
#endif  // defined(HIFIMINI)

  data->input_zero_point = input->params.zero_point;
  data->output_zero_point = output->params.zero_point;

  const AnetRuntimeStatus scratch_status = context->RequestScratchBufferInArena(
      context, batch_size * num_filters * sizeof(int32_t),
      &(data->scratch_tensor_index));
  ANET_RUNTIME_ENSURE_OK(context, scratch_status);
  const AnetRuntimeStatus scratch_output_status =
      context->RequestScratchBufferInArena(
          context, batch_size * num_units * sizeof(int32_t),
          &(data->scratch_output_tensor_index));
  ANET_RUNTIME_ENSURE_OK(context, scratch_output_status);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(weights_time);
  micro_context->DeallocateTempAnetRuntimeTensor(weights_feature);
  if (bias != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(bias);
  }
  micro_context->DeallocateTempAnetRuntimeTensor(activation_state);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
#else
  return PrepareSvdf(context, node);
#endif  // defined(HIFIMINI) || defined(HIFI3) || defined(HIFI4) ||
        // defined(HIFI5)
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFIMINI) || defined(HIFI3) || defined(HIFI4) || defined(HIFI5)

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kSvdfInputTensor);
  AnetRuntimeTensor* weights_time =
      micro_context->AllocateTempInputTensor(node, kSvdfWeightsTimeTensor);

  AnetRuntimeStatus status;
  if (input->type == kAnetRuntimeInt8 && weights_time->type == kAnetRuntimeInt16) {
    status = PrepareInt8(context, node);
  } else {
    status = PrepareSvdf(context, node);
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(weights_time);

  return status;
#else
  return PrepareSvdf(context, node);
#endif  // defined(HIFIMINI) || defined(HIFI3) || defined(HIFI4) ||
        // defined(HIFI5)
}

AnetRuntimeStatus EvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = static_cast<AnetRuntimeSVDFParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfInputTensor);
  const AnetRuntimeEvalTensor* weights_feature =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfWeightsFeatureTensor);
  const AnetRuntimeEvalTensor* weights_time =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfWeightsTimeTensor);
  // TODO(#1751): account for optional bias tensor
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 5)
          ? anet_runtime::micro::GetEvalInput(context, node, kSvdfBiasTensor)
          : nullptr;
  AnetRuntimeEvalTensor* activation_state = anet_runtime::micro::GetMutableEvalInput(
      context, node, kSvdfInputActivationStateTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSvdfOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataSvdf& data = *(static_cast<const OpDataSvdf*>(node->user_data));

#if defined(HIFIMINI)
  return EvalIntegerSvdfHifimini(context, node, input, weights_feature,
                                 weights_time, bias, params, activation_state,
                                 output, data);
#elif defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
  return EvalIntegerSvdfHifi(context, node, input, weights_feature,
                             weights_time, bias, params, activation_state,
                             output, data);
#else
  EvalInt16SvdfReference(context, node, input, weights_feature, weights_time,
                         bias, params, activation_state, output, data);
  return kAnetRuntimeOk;
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = static_cast<AnetRuntimeSVDFParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfInputTensor);
  const AnetRuntimeEvalTensor* weights_feature =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfWeightsFeatureTensor);
  const AnetRuntimeEvalTensor* weights_time =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfWeightsTimeTensor);
  // TODO(#1751): account for optional bias tensor
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 5)
          ? anet_runtime::micro::GetEvalInput(context, node, kSvdfBiasTensor)
          : nullptr;
  AnetRuntimeEvalTensor* activation_state = anet_runtime::micro::GetMutableEvalInput(
      context, node, kSvdfInputActivationStateTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSvdfOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataSvdf& data = *(static_cast<const OpDataSvdf*>(node->user_data));

  switch (weights_feature->type) {
    case kAnetRuntimeFloat32: {
      EvalFloatSvdfReference(
          context, node, input, weights_feature, weights_time, bias, params,
          data.scratch_tensor_index, activation_state, output);
      break;
    }

    case kAnetRuntimeInt8: {
      switch (weights_time->type) {
        case kAnetRuntimeInt16: {
          return EvalInt8(context, node);
        }

        case kAnetRuntimeInt8: {
          EvalInt8SvdfReference(context, node, input, weights_feature,
                                weights_time, bias, params, activation_state,
                                output, data);
          break;
        }

        default: {
          MicroPrintf("Type %s not currently supported.",
                      AnetRuntimeTypeGetName(weights_time->type));
          return kAnetRuntimeError;
        }
      }
      break;
    }

    default: {
      MicroPrintf("Type %s not currently supported.",
                  AnetRuntimeTypeGetName(weights_feature->type));
      return kAnetRuntimeError;
    }
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SVDF() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);
}

ANET_MICRO_RUNTIMERegistration Register_SVDF_INT8() {
  return anet_runtime::micro::RegisterOp(Init, PrepareInt8, EvalInt8);
}

}  // namespace micro
}  // namespace anet_runtime
