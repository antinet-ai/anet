#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/mean.h"
#include "anet_runtime/micro/kernels/internal/reference/reduce.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/reduce.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

// Evaluation writes each input element into the output element addressed by
// its coordinates outside the reduced axes, so the output must have exactly
// that many elements. The axes are fixed in the model like the output shape.
AnetRuntimeStatus CheckReducedOutputShape(AnetRuntimeContext* context,
                                          const AnetRuntimeTensor* input,
                                          const AnetRuntimeTensor* axis,
                                          const AnetRuntimeTensor* output) {
  ANET_RUNTIME_ENSURE(context, axis->data.raw != nullptr);
  const int input_rank = NumDimensions(input);
  bool is_reduced[RuntimeShape::kMaxSmallSize] = {};
  ANET_RUNTIME_ENSURE(context, input_rank <= RuntimeShape::kMaxSmallSize);
  const int32_t* axis_data = GetTensorData<int32_t>(axis);
  for (int64_t i = 0; i < NumElements(axis); ++i) {
    int dimension = axis_data[i];
    if (dimension < 0) {
      dimension += input_rank;
    }
    ANET_RUNTIME_ENSURE(context, dimension >= 0 && dimension < input_rank);
    is_reduced[dimension] = true;
  }
  int64_t kept_elements = 1;
  for (int dimension = 0; dimension < input_rank; ++dimension) {
    if (!is_reduced[dimension]) {
      kept_elements *= SizeOfDimension(input, dimension);
    }
  }
  ANET_RUNTIME_ENSURE(context, NumElements(output) == kept_elements);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus PrepareSimple(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           int32_t* multiplier, int* shift) {
  MicroContext* micro_context = GetMicroContext(context);

  // Inputs Tensor (dtype depends on quantization):
  // [0] = Input
  // [1] = Axis
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kReduceInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);

  // Outputs Tensor (dtype depends on quantization):
  // [0] = Output

  // Validate number of inputs and outputs
  ANET_RUNTIME_ENSURE_EQ(context, node->inputs->size, 2);
  ANET_RUNTIME_ENSURE_EQ(context, node->outputs->size, 1);

  // Validate axis type
  AnetRuntimeTensor* axis =
      micro_context->AllocateTempInputTensor(node, kReduceAxisTensor);
  ANET_RUNTIME_ENSURE(context, axis != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, axis->type, kAnetRuntimeInt32);
  AnetRuntimeTensor* reduced_output =
      micro_context->AllocateTempOutputTensor(node, kReduceOutputTensor);
  ANET_RUNTIME_ENSURE(context, reduced_output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, reduced_output->type, input->type);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckReducedOutputShape(context, input, axis, reduced_output));
  micro_context->DeallocateTempAnetRuntimeTensor(reduced_output);

  if (input->type == kAnetRuntimeInt8) {
    AnetRuntimeTensor* output =
        micro_context->AllocateTempOutputTensor(node, kReduceOutputTensor);
    ANET_RUNTIME_ENSURE(context, output != nullptr);
    const double real_multiplier = static_cast<double>(input->params.scale) /
                                   static_cast<double>(output->params.scale);
    ANET_RUNTIME_ENSURE_STATUS(
        QuantizeMultiplier(real_multiplier, multiplier, shift));
    micro_context->DeallocateTempAnetRuntimeTensor(output);
  }
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  return kAnetRuntimeOk;
}

void ResolveAxis(const int* axis_data, int axis_count,
                 anet_runtime::micro::MeanParams* op_params) {
  int i = 0;
  for (; i < axis_count && i < 4; ++i) {
    op_params->axis[i] = static_cast<int16_t>(axis_data[i]);
  }
  for (; i < 4; ++i) {
    op_params->axis[i] = 1;
  }
  op_params->axis_count = axis_count;
}

template <typename T>
AnetRuntimeStatus QuantizedMeanOrSum(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                int* input_iter, int* resolved_axis,
                                int32_t* temp_sum, OpDataReduce* op_data,
                                bool compute_sum) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kReduceInputTensor);
  const AnetRuntimeEvalTensor* axis =
      anet_runtime::micro::GetEvalInput(context, node, kReduceAxisTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kReduceOutputTensor);
  AnetRuntimeReducerParams* params =
      static_cast<AnetRuntimeReducerParams*>(node->builtin_data);

  bool result = reference_ops::QuantizedMeanOrSumExtraArgs<T, int32_t>(
      anet_runtime::micro::GetTensorData<T>(input), op_data->input_zp,
      op_data->input_scale, &input->dims->data[0], input->dims->size,
      anet_runtime::micro::GetTensorData<T>(output), op_data->output_scale,
      op_data->multiplier, op_data->shift, op_data->output_zp,
      &output->dims->data[0], output->dims->size,
      anet_runtime::micro::GetTensorData<int>(axis), op_data->num_axis,
      params->keep_dims, input_iter, resolved_axis, temp_sum, compute_sum);
  ANET_RUNTIME_ENSURE(context, result);

  return kAnetRuntimeOk;
}

template <typename integer_type>
AnetRuntimeStatus EvalIntegerMean(AnetRuntimeContext* context, AnetRuntimeNode* node,
                             int num_axis, OpDataReduce* op_data,
                             int* input_iter, int* resolved_axis) {
  int32_t* temp_sum = static_cast<int32_t*>(
      context->GetScratchBuffer(context, op_data->scratch_accumulator_idx));

  QuantizedMeanOrSum<integer_type>(context, node, input_iter, resolved_axis,
                                   temp_sum, op_data, /*compute_sum=*/false);

  return kAnetRuntimeOk;
}

enum MinMaxEvalType { kEvalMin, kEvalMax };

template <typename T>
struct MinMaxReducerCompare {
  MinMaxReducerCompare() = delete;
  MinMaxReducerCompare(MinMaxEvalType evalType) : type_(evalType) {};

  constexpr T initialValue() const {
    return (type_ == kEvalMin) ? std::numeric_limits<T>::max()
                               : std::numeric_limits<T>::lowest();
  }

  // should be able to use "auto" keyword here, but GCC and Clang blow a fuse
  T (*compare())(const T, const T) {
    if (type_ == kEvalMin) {
      return [](const T current, const T in) -> T {
        return (in < current) ? in : current;
      };
    } else {
      return [](const T current, const T in) -> T {
        return (in > current) ? in : current;
      };
    }
  }

 private:
  MinMaxEvalType type_;
};

AnetRuntimeStatus EvalMinMaxHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                              OpDataReduce* op_data, MinMaxEvalType evalType) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kReduceInputTensor);
  const AnetRuntimeEvalTensor* axis =
      anet_runtime::micro::GetEvalInput(context, node, kReduceAxisTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kReduceOutputTensor);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  AnetRuntimeReducerParams* params =
      static_cast<AnetRuntimeReducerParams*>(node->builtin_data);

  // Interpret an axis tensor with null dimensions as a scalar
  int num_axis = static_cast<int>(ElementCount(*axis->dims));
  int* input_iter = static_cast<int*>(
      context->GetScratchBuffer(context, op_data->scratch_input_iter_idx));
  int* resolved_axis = static_cast<int*>(
      context->GetScratchBuffer(context, op_data->scratch_resolved_axis_idx));
  switch (input->type) {
    case kAnetRuntimeFloat32: {
      MinMaxReducerCompare<float> reducer(evalType);
      ANET_RUNTIME_ENSURE(
          context,
          reference_ops::ReduceGeneric<float>(
              anet_runtime::micro::GetTensorData<float>(input), input->dims->data,
              input->dims->size, anet_runtime::micro::GetTensorData<float>(output),
              output->dims->data, output->dims->size,
              anet_runtime::micro::GetTensorData<int>(axis), num_axis,
              params->keep_dims, input_iter, resolved_axis,
              reducer.initialValue(), reducer.compare()));
    } break;
    case kAnetRuntimeInt8: {
      MinMaxReducerCompare<int8_t> reducer(evalType);
      ANET_RUNTIME_ENSURE_EQ(context, static_cast<double>(op_data->input_scale),
                        static_cast<double>(op_data->output_scale));
      ANET_RUNTIME_ENSURE_EQ(context, op_data->input_zp, op_data->output_zp);
      ANET_RUNTIME_ENSURE(
          context,
          reference_ops::ReduceGeneric<int8_t>(
              anet_runtime::micro::GetTensorData<int8_t>(input), input->dims->data,
              input->dims->size, anet_runtime::micro::GetTensorData<int8_t>(output),
              output->dims->data, output->dims->size,
              anet_runtime::micro::GetTensorData<int>(axis), num_axis,
              params->keep_dims, input_iter, resolved_axis,
              reducer.initialValue(), reducer.compare()));
    } break;
    default:
      MicroPrintf("Only float32 and int8 types are supported.");
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeStatus PrepareMinMaxHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                 OpDataReduce* op_data) {
  ANET_RUNTIME_ENSURE_OK(context, PrepareSimple(context, node, &op_data->multiplier,
                                           &op_data->shift));

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kReduceInputTensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kReduceOutputTensor);
  AnetRuntimeTensor* axis =
      micro_context->AllocateTempInputTensor(node, kReduceAxisTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE(context, axis != nullptr);

  op_data->input_zp = input->params.zero_point;
  op_data->input_scale = input->params.scale;
  op_data->output_zp = output->params.zero_point;
  op_data->output_scale = output->params.scale;
  op_data->num_output_elements = NumElements(output);
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, sizeof(int) * input->dims->size,
      &op_data->scratch_input_iter_idx));
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, sizeof(int) * static_cast<int>(ElementCount(*axis->dims)),
      &op_data->scratch_resolved_axis_idx));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus PrepareMeanOrSumHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                    OpDataReduce* op_data) {
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kReduceInputTensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kReduceOutputTensor);
  AnetRuntimeTensor* axis =
      micro_context->AllocateTempInputTensor(node, kReduceAxisTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE(context, axis != nullptr);
  if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) {
    const double real_multiplier = static_cast<double>(input->params.scale) /
                                   static_cast<double>(output->params.scale);
    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(
        real_multiplier, &op_data->multiplier, &op_data->shift));
  }

  op_data->num_axis = NumElements(axis);
  op_data->num_output_elements = NumElements(output);

  if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, sizeof(int32_t) * op_data->num_output_elements,
        &op_data->scratch_accumulator_idx));
    op_data->input_zp = input->params.zero_point;
    op_data->input_scale = input->params.scale;
    op_data->output_zp = output->params.zero_point;
    op_data->output_scale = output->params.scale;
  }
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, sizeof(int) * input->dims->size,
      &op_data->scratch_input_iter_idx));
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, sizeof(int) * op_data->num_axis,
      &op_data->scratch_resolved_axis_idx));

  ANET_RUNTIME_ENSURE_OK(
      context,
      PrepareSimple(context, node, &(op_data->multiplier), &(op_data->shift)));
  // TODO(b/144955155): Support uint8_t(b/144955155) and int8_t(b/144955018)
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus PrepareAllHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                              OpDataReduce* op_data) {
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kReduceInputTensor);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kReduceOutputTensor);
  AnetRuntimeTensor* axis =
      micro_context->AllocateTempInputTensor(node, kReduceAxisTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE(context, axis != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeBool);

  ANET_RUNTIME_ENSURE_OK(context, PrepareSimple(context, node, &op_data->multiplier,
                                           &op_data->shift));

  op_data->input_zp = input->params.zero_point;
  op_data->input_scale = input->params.scale;
  op_data->output_zp = output->params.zero_point;
  op_data->output_scale = output->params.scale;
  op_data->num_output_elements = NumElements(output);
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, sizeof(int) * input->dims->size,
      &op_data->scratch_input_iter_idx));
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, sizeof(int) * static_cast<int>(ElementCount(*axis->dims)),
      &op_data->scratch_resolved_axis_idx));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalMeanHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                            OpDataReduce* op_data) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kReduceInputTensor);
  const AnetRuntimeEvalTensor* axis =
      anet_runtime::micro::GetEvalInput(context, node, kReduceAxisTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kReduceOutputTensor);
  AnetRuntimeReducerParams* params =
      reinterpret_cast<AnetRuntimeReducerParams*>(node->builtin_data);

  int num_axis = static_cast<int>(ElementCount(*axis->dims));
  int* input_iter = static_cast<int*>(
      context->GetScratchBuffer(context, op_data->scratch_input_iter_idx));
  int* resolved_axis = static_cast<int*>(
      context->GetScratchBuffer(context, op_data->scratch_resolved_axis_idx));

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      anet_runtime::micro::MeanParams op_params;
      ResolveAxis(anet_runtime::micro::GetTensorData<int>(axis), num_axis,
                  &op_params);

      // Special case mean implementation exists for 4D mean across axes 1
      // and 2.
      bool special_case_4d_axes_1_and_2 =
          input->dims->size == 4 && op_params.axis_count == 2 &&
          ((op_params.axis[0] == 1 && op_params.axis[1] == 2) ||
           (op_params.axis[0] == 2 && op_params.axis[1] == 1));

      // Defer to specialized implementation for 4D Mean across axes 1 & 2.
      if (params->keep_dims && special_case_4d_axes_1_and_2) {
        reference_ops::Mean(op_params, anet_runtime::micro::GetTensorShape(input),
                            anet_runtime::micro::GetTensorData<float>(input),
                            anet_runtime::micro::GetTensorShape(output),
                            anet_runtime::micro::GetTensorData<float>(output));
      } else {
        ANET_RUNTIME_ENSURE(
            context,
            reference_ops::Mean(
                anet_runtime::micro::GetTensorData<float>(input), input->dims->data,
                input->dims->size, anet_runtime::micro::GetTensorData<float>(output),
                output->dims->data, output->dims->size,
                anet_runtime::micro::GetTensorData<int>(axis), num_axis,
                params->keep_dims, input_iter, resolved_axis,
                anet_runtime::micro::GetTensorData<float>(output)));
      }
    } break;
    case kAnetRuntimeInt8: {
      ANET_RUNTIME_ENSURE_OK(
          context, EvalIntegerMean<int8_t>(context, node, num_axis, op_data,
                                           input_iter, resolved_axis));
    } break;
    case kAnetRuntimeInt16: {
      ANET_RUNTIME_ENSURE_OK(
          context, EvalIntegerMean<int16_t>(context, node, num_axis, op_data,
                                            input_iter, resolved_axis));
    } break;
    default:
      ANET_RUNTIME_ENSURE_MSG(context, false,
                         "Currently, only float32, int8 or int16 input type "
                         "is supported.");
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalMaxHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           OpDataReduce* op_data) {
  return EvalMinMaxHelper(context, node, op_data, kEvalMax);
}

AnetRuntimeStatus EvalMinHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           OpDataReduce* op_data) {
  return EvalMinMaxHelper(context, node, op_data, kEvalMin);
}

AnetRuntimeStatus EvalSumHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           OpDataReduce* op_data) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kReduceInputTensor);
  const AnetRuntimeEvalTensor* axis =
      anet_runtime::micro::GetEvalInput(context, node, kReduceAxisTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kReduceOutputTensor);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  AnetRuntimeReducerParams* params =
      static_cast<AnetRuntimeReducerParams*>(node->builtin_data);

  // Interpret an axis tensor with null dimensions as a scalar.
  int num_axis = static_cast<int>(ElementCount(*axis->dims));
  int* input_iter = static_cast<int*>(
      context->GetScratchBuffer(context, op_data->scratch_input_iter_idx));
  int* resolved_axis = static_cast<int*>(
      context->GetScratchBuffer(context, op_data->scratch_resolved_axis_idx));

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      ANET_RUNTIME_ENSURE(
          context,
          reference_ops::ReduceGeneric<float>(
              anet_runtime::micro::GetTensorData<float>(input), input->dims->data,
              input->dims->size, anet_runtime::micro::GetTensorData<float>(output),
              output->dims->data, output->dims->size,
              anet_runtime::micro::GetTensorData<int>(axis), num_axis,
              params->keep_dims, input_iter, resolved_axis, /*init_value=*/0.f,
              [](const float current, const float in) -> float {
                return in + current;
              }));
    } break;
    case kAnetRuntimeInt8: {
      int32_t* temp_sum = static_cast<int32_t*>(
          context->GetScratchBuffer(context, op_data->scratch_accumulator_idx));
      QuantizedMeanOrSum<int8_t>(context, node, input_iter, resolved_axis,
                                 temp_sum, op_data, /*compute_sum=*/true);
    } break;
    case kAnetRuntimeInt16: {
      int32_t* temp_sum = static_cast<int32_t*>(
          context->GetScratchBuffer(context, op_data->scratch_accumulator_idx));
      QuantizedMeanOrSum<int16_t>(context, node, input_iter, resolved_axis,
                                  temp_sum, op_data, /*compute_sum=*/true);
    } break;
    default:
      MicroPrintf("Only float32, int8, and int16 types are supported.");
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalAllHelper(AnetRuntimeContext* context, AnetRuntimeNode* node,
                           OpDataReduce* op_data) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kReduceInputTensor);
  const AnetRuntimeEvalTensor* axis =
      anet_runtime::micro::GetEvalInput(context, node, kReduceAxisTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kReduceOutputTensor);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  AnetRuntimeReducerParams* params =
      static_cast<AnetRuntimeReducerParams*>(node->builtin_data);

  // Interpret an axis tensor with null dimensions as a scalar
  int num_axis = static_cast<int>(ElementCount(*axis->dims));
  int* input_iter = static_cast<int*>(
      context->GetScratchBuffer(context, op_data->scratch_input_iter_idx));
  int* resolved_axis = static_cast<int*>(
      context->GetScratchBuffer(context, op_data->scratch_resolved_axis_idx));
  switch (input->type) {
    case kAnetRuntimeBool:
      ANET_RUNTIME_ENSURE(
          context,
          reference_ops::ReduceGeneric<bool>(
              anet_runtime::micro::GetTensorData<bool>(input), input->dims->data,
              input->dims->size, anet_runtime::micro::GetTensorData<bool>(output),
              output->dims->data, output->dims->size,
              anet_runtime::micro::GetTensorData<int>(axis), num_axis,
              params->keep_dims, input_iter, resolved_axis, true,
              [](const bool current, const bool in) -> bool {
                return in && current;
              }));
      break;
    default:
      MicroPrintf("Only Bool is accepted as input type.");
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
