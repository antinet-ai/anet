#include <math.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/activation_utils.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/svdf.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
/**
 * This version of SVDF is specific to Antinet micro runtime. It contains the following
 * differences between the Antinet runtime version:
 *
 * 1.) Scratch tensor allocation - scratch tensors must be known ahead of time
 * for the Micro interpreter.
 * 2.) Output dimensions - the Antinet runtime version determines output size and runtime
 * and resizes the output tensor. Micro runtime does not support tensor
 * resizing.
 */

const int kSvdfInputTensor = 0;
const int kSvdfWeightsFeatureTensor = 1;
const int kSvdfWeightsTimeTensor = 2;
const int kSvdfBiasTensor = 3;
const int kSvdfInputActivationStateTensor =
    4;  // This is a variable tensor, and will be modified by this op.
const int kSvdfOutputTensor = 0;

// The accumulations below run over model-sized dimensions with model-chosen
// biases, so they are summed in 64 bits and saturated to the int32_t range the
// rest of the arithmetic assumes; without overflow the result is unchanged.
namespace {
int32_t SaturateToInt32(int64_t value) {
  return static_cast<int32_t>(
      std::clamp<int64_t>(value, std::numeric_limits<int32_t>::min(),
                          std::numeric_limits<int32_t>::max()));
}
}  // namespace

template <typename T>
void EvalIntegerSvdfReference(AnetRuntimeContext* context, AnetRuntimeNode* node,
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

  int32_t* scratch_tensor = static_cast<int32_t*>(
      context->GetScratchBuffer(context, data.scratch_tensor_index));
  int32_t* scratch_output_tensor = static_cast<int32_t*>(
      context->GetScratchBuffer(context, data.scratch_output_tensor_index));

  // Shift states.
  T* const state_ptr = anet_runtime::micro::GetTensorData<T>(activation_state_tensor);

  // Left shift the activation_state.
  {
    T* new_state_start = state_ptr;
    const T* old_state_start = state_ptr + 1;
    const T* old_state_end = state_ptr + n_batch * n_filter * n_memory;
    while (old_state_start != old_state_end) {
      *new_state_start++ = *old_state_start++;
    }
  }

  // Note: no need to clear the latest activation, matmul is not accumulative.

  // Feature matmul.
  {
    T* state = anet_runtime::micro::GetTensorData<T>(activation_state_tensor);
    const int8_t* input = anet_runtime::micro::GetTensorData<int8_t>(input_tensor);
    const int8_t* weight_feature =
        anet_runtime::micro::GetTensorData<int8_t>(weights_feature_tensor);
    const int32_t output_max = std::numeric_limits<T>::max();
    const int32_t output_min = std::numeric_limits<T>::min();
    T* result_in_batch = state + (n_memory - 1);
    for (int b = 0; b < n_batch; b++) {
      const int8_t* matrix_ptr = weight_feature;
      for (int r = 0; r < n_filter; r++) {
        int64_t feature_sum = 0;
        const int8_t* vector_in_batch = input + b * n_input;
        for (int c = 0; c < n_input; c++) {
          feature_sum +=
              *matrix_ptr++ * (*vector_in_batch++ - data.input_zero_point);
        }
        int32_t dot_prod = SaturateToInt32(feature_sum);
        dot_prod = MultiplyByQuantizedMultiplier(
            dot_prod, data.effective_scale_1_a, data.effective_scale_1_b);
        dot_prod = std::clamp(dot_prod, output_min, output_max);
        // The int16 version of the op assumes a zero_point of 0.  This
        // code accounts for the potentially non-zero zero_point for the int8
        // version of the op.
        *result_in_batch = data.activation_state_zero_point + dot_prod;
        result_in_batch += n_memory;
      }
    }
  }

  // Time.
  {
    for (int b = 0; b < n_batch; ++b) {
      int32_t* scratch_ptr_batch = scratch_tensor + b * n_filter;

      // Perform batched vector dot product:
      const T* vector1_ptr =
          anet_runtime::micro::GetTensorData<T>(weights_time_tensor);
      const T* vector2_ptr =
          anet_runtime::micro::GetTensorData<T>(activation_state_tensor) +
          b * n_memory * n_filter;

      for (int i = 0; i < n_filter; i++) {
        int64_t time_sum = 0;
        for (int j = 0; j < n_memory; j++) {
          time_sum += static_cast<int64_t>(*vector1_ptr++) *
                      (*vector2_ptr++ - data.activation_state_zero_point);
        }
        *scratch_ptr_batch = SaturateToInt32(time_sum);
        scratch_ptr_batch++;
      }
    }
  }

  // Reduce, add bias, rescale, activation.
  {
    // Add bias.
    if (bias_tensor) {
      // Vector batch assign:
      const int32_t* bias_data =
          anet_runtime::micro::GetTensorData<int32_t>(bias_tensor);
      for (int i = 0; i < n_batch; ++i) {
        int32_t* output_ptr = scratch_output_tensor + i * n_unit;
        const int32_t* bias_ptr = bias_data;
        for (int j = 0; j < n_unit; ++j) {
          *output_ptr++ = *bias_ptr++;
        }
      }
    } else {
      int32_t* output_ptr = scratch_output_tensor;
      for (int i = 0; i < n_batch * n_unit; ++i) {
        *output_ptr++ = 0;
      }
    }

    // Reduce.
    for (int b = 0; b < n_batch; ++b) {
      int32_t* output_temp_ptr = scratch_output_tensor + b * n_unit;
      int32_t* scratch_ptr_batch = scratch_tensor + b * n_filter;

      // Reduction sum vector
      for (int i = 0; i < n_unit; ++i) {
        int64_t unit_sum = output_temp_ptr[i];
        for (int j = 0; j < n_rank; ++j) {
          unit_sum += *scratch_ptr_batch++;
        }
        output_temp_ptr[i] = SaturateToInt32(unit_sum);
      }
    }

    // Rescale.
    const int32_t output_max = std::numeric_limits<int8_t>::max();
    const int32_t output_min = std::numeric_limits<int8_t>::min();
    for (int i = 0; i < n_batch * n_unit; ++i) {
      int32_t x1 = scratch_output_tensor[i];
      int32_t x2 = MultiplyByQuantizedMultiplier(x1, data.effective_scale_2_a,
                                                 data.effective_scale_2_b);
      int32_t x3 = x2 + data.output_zero_point;
      int32_t x4 = std::clamp(x3, output_min, output_max);
      anet_runtime::micro::GetTensorData<int8_t>(output_tensor)[i] =
          static_cast<int8_t>(x4);
    }
  }
}

/**
 * Generate two versions of the integer code.  One with int16_t type for the
 * time weights and the activation state, and another one with int8_t for the
 * same.
 */

void EvalInt16SvdfReference(AnetRuntimeContext* context, AnetRuntimeNode* node,
                            const AnetRuntimeEvalTensor* input_tensor,
                            const AnetRuntimeEvalTensor* weights_feature_tensor,
                            const AnetRuntimeEvalTensor* weights_time_tensor,
                            const AnetRuntimeEvalTensor* bias_tensor,
                            const AnetRuntimeSVDFParams* params,
                            AnetRuntimeEvalTensor* activation_state_tensor,
                            AnetRuntimeEvalTensor* output_tensor,
                            const OpDataSvdf& data) {
  EvalIntegerSvdfReference<int16_t>(
      context, node, input_tensor, weights_feature_tensor, weights_time_tensor,
      bias_tensor, params, activation_state_tensor, output_tensor, data);
}

void EvalInt8SvdfReference(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           const AnetRuntimeEvalTensor* input_tensor,
                           const AnetRuntimeEvalTensor* weights_feature_tensor,
                           const AnetRuntimeEvalTensor* weights_time_tensor,
                           const AnetRuntimeEvalTensor* bias_tensor,
                           const AnetRuntimeSVDFParams* params,
                           AnetRuntimeEvalTensor* activation_state_tensor,
                           AnetRuntimeEvalTensor* output_tensor,
                           const OpDataSvdf& data) {
  EvalIntegerSvdfReference<int8_t>(
      context, node, input_tensor, weights_feature_tensor, weights_time_tensor,
      bias_tensor, params, activation_state_tensor, output_tensor, data);
}

static inline void ApplyTimeWeightsBiasAndActivation(
    int batch_size, int memory_size, int num_filters, int num_units, int rank,
    const float* const weights_time_ptr, const float* const bias_ptr,
    AnetRuntimeFusedActivation activation, float* const state_ptr,
    float* const scratch_ptr, float* const output_ptr) {
  // Compute matmul(activation_state, weights_time).
  for (int b = 0; b < batch_size; ++b) {
    // Perform batched vector dot product:
    float* scratch_ptr_batch = scratch_ptr + b * num_filters;
    const float* vector1_ptr = weights_time_ptr;
    const float* vector2_ptr = state_ptr + b * memory_size * num_filters;
    for (int i = 0; i < num_filters; ++i) {
      *scratch_ptr_batch = 0.f;
      for (int j = 0; j < memory_size; ++j) {
        *scratch_ptr_batch += *vector1_ptr++ * *vector2_ptr++;
      }
      scratch_ptr_batch++;
    }
  }

  // Initialize output with bias if provided.
  if (bias_ptr) {
    // VectorBatchVectorAssign
    for (int i = 0; i < batch_size; ++i) {
      float* output_data = output_ptr + i * num_units;
      const float* bias_data = bias_ptr;
      for (int j = 0; j < num_units; ++j) {
        *output_data++ = *bias_data++;
      }
    }
  } else {
    float* output_data = output_ptr;
    for (int i = 0; i < batch_size * num_units; ++i) {
      *output_data++ = 0.0f;
    }
  }

  // Reduction sum.
  for (int b = 0; b < batch_size; ++b) {
    float* output_ptr_batch = output_ptr + b * num_units;
    float* scratch_ptr_batch = scratch_ptr + b * num_filters;

    // Reduction sum vector
    for (int i = 0; i < num_units; ++i) {
      for (int j = 0; j < rank; j++) {
        output_ptr_batch[i] += *scratch_ptr_batch++;
      }
    }
  }

  // Apply activation.
  for (int b = 0; b < batch_size; ++b) {
    float* output_ptr_batch = output_ptr + b * num_units;
    for (int i = 0; i < num_units; ++i) {
      *output_ptr_batch =
          anet_runtime::ops::micro::ActivationValFloat(activation, *output_ptr_batch);
      ++output_ptr_batch;
    }
  }
}

void EvalFloatSvdfReference(
    AnetRuntimeContext* context, AnetRuntimeNode* node, const AnetRuntimeEvalTensor* input,
    const AnetRuntimeEvalTensor* weights_feature,
    const AnetRuntimeEvalTensor* weights_time, const AnetRuntimeEvalTensor* bias,
    const AnetRuntimeSVDFParams* params, int scratch_tensor_index,
    AnetRuntimeEvalTensor* activation_state, AnetRuntimeEvalTensor* output) {
  const int rank = params->rank;
  const int batch_size = input->dims->data[0];
  const int input_size = input->dims->data[1];
  const int num_filters = weights_feature->dims->data[0];
  const int num_units = num_filters / rank;
  const int memory_size = weights_time->dims->data[1];

  const float* weights_feature_ptr =
      anet_runtime::micro::GetTensorData<float>(weights_feature);
  const float* weights_time_ptr =
      anet_runtime::micro::GetTensorData<float>(weights_time);
  // TODO(#1751): account for optional bias tensor
  const float* bias_ptr = anet_runtime::micro::GetTensorData<float>(bias);
  const float* input_ptr = anet_runtime::micro::GetTensorData<float>(input);

  float* state_ptr = anet_runtime::micro::GetTensorData<float>(activation_state);

  ANET_RUNTIME_DCHECK(context != nullptr);

  float* scratch_ptr = static_cast<float*>(
      context->GetScratchBuffer(context, scratch_tensor_index));

  float* output_ptr = anet_runtime::micro::GetTensorData<float>(output);

  // Left shift the activation_state.
  {
    float* new_state_start = state_ptr;
    const float* old_state_start = state_ptr + 1;
    const float* old_state_end =
        state_ptr + batch_size * num_filters * memory_size;
    while (old_state_start != old_state_end) {
      *new_state_start++ = *old_state_start++;
    }
  }

  // Note: no need to clear the latest activation, matmul is not accumulative.

  // Compute conv1d(inputs, weights_feature).
  // The activation_state's rightmost column is used to save current cycle
  // activation. This is achieved by starting at state_ptr[memory_size - 1] and
  // having the stride equal to memory_size.

  // Perform batched matrix vector multiply operation:
  {
    const float* matrix = weights_feature_ptr;
    const float* vector = input_ptr;
    float* result = &state_ptr[memory_size - 1];
    float* result_in_batch = result;
    for (int i = 0; i < batch_size; ++i) {
      const float* matrix_ptr = matrix;
      for (int j = 0; j < num_filters; ++j) {
        float dot_prod = 0.0f;
        const float* vector_in_batch = vector + i * input_size;
        for (int k = 0; k < input_size; ++k) {
          dot_prod += *matrix_ptr++ * *vector_in_batch++;
        }
        *result_in_batch = dot_prod;
        result_in_batch += memory_size;
      }
    }
  }

  ApplyTimeWeightsBiasAndActivation(
      batch_size, memory_size, num_filters, num_units, rank, weights_time_ptr,
      bias_ptr, params->activation, state_ptr, scratch_ptr, output_ptr);
}

AnetRuntimeStatus PrepareSvdf(AnetRuntimeContext* context, AnetRuntimeNode* node) {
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
  OpDataSvdf* data = static_cast<OpDataSvdf*>(node->user_data);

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

}  // namespace micro

const int kSvdfInputTensor = 0;
const int kSvdfWeightsFeatureTensor = 1;
const int kSvdfWeightsTimeTensor = 2;
const int kSvdfBiasTensor = 3;
const int kSvdfInputActivationStateTensor = 4;
const int kSvdfOutputTensor = 0;

}  // namespace anet_runtime
