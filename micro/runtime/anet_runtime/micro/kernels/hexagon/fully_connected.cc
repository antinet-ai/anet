#include "anet_runtime/micro/kernels/fully_connected.h"

#include <algorithm>
#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_log.h"
#include "third_party/hexagon/hexagon_anet_micro_runtime_translation_fully_connected.h"

namespace anet_runtime {
namespace micro {
namespace {

struct HexagonOpDataFullyConnected {
  struct OpDataFullyConnected reference_op_data;
  int32_t* converted_bias;
  int input_u8_scratch_index;
  int output_s32_scratch_index;
  int optimizable;
};

AnetRuntimeStatus EvalFloat(AnetRuntimeContext* context, AnetRuntimeNode* node,
                       AnetRuntimeFusedActivation activation,
                       const AnetRuntimeEvalTensor* input,
                       const AnetRuntimeEvalTensor* filter,
                       const AnetRuntimeEvalTensor* bias, AnetRuntimeEvalTensor* output) {
  float output_activation_min, output_activation_max;
  CalculateActivationRange(activation, &output_activation_min,
                           &output_activation_max);
  FullyConnectedParams op_params;
  op_params.float_activation_min = output_activation_min;
  op_params.float_activation_max = output_activation_max;

  const float* bias_data =
      nullptr != bias ? GetTensorData<float>(bias) : nullptr;

  reference_ops::FullyConnected(
      op_params, GetTensorShape(input), GetTensorData<float>(input),
      GetTensorShape(filter), GetTensorData<float>(filter),
      GetTensorShape(bias), bias_data, GetTensorShape(output),
      GetTensorData<float>(output));
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalQuantizedInt8(AnetRuntimeContext* context, AnetRuntimeNode* node,
                               const HexagonOpDataFullyConnected& data,
                               const AnetRuntimeEvalTensor* input,
                               const AnetRuntimeEvalTensor* filter,
                               const AnetRuntimeEvalTensor* bias,
                               AnetRuntimeEvalTensor* output) {
  FullyConnectedParams op_params;
  op_params.input_offset = -data.reference_op_data.input_zero_point;
  op_params.weights_offset = -data.reference_op_data.filter_zero_point;
  op_params.output_offset = data.reference_op_data.output_zero_point;
  op_params.output_multiplier = data.reference_op_data.output_multiplier;
  // TODO(b/138810107): Figure out whether output shift should be inverted
  op_params.output_shift = data.reference_op_data.output_shift;
  op_params.quantized_activation_min =
      data.reference_op_data.output_activation_min;
  op_params.quantized_activation_max =
      data.reference_op_data.output_activation_max;

  const int32_t* bias_data =
      nullptr != bias ? GetTensorData<int32_t>(bias) : nullptr;

  reference_integer_ops::FullyConnected(
      op_params, GetTensorShape(input), GetTensorData<int8_t>(input),
      GetTensorShape(filter), GetTensorData<int8_t>(filter),
      GetTensorShape(bias), bias_data, GetTensorShape(output),
      GetTensorData<int8_t>(output));

  return kAnetRuntimeOk;
}

void HexagonFullyConnectedOptimizationEvaluation(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    HexagonOpDataFullyConnected* data) {
  const AnetRuntimeEvalTensor* input =
      GetEvalInput(context, node, kFullyConnectedInputTensor);
  const AnetRuntimeEvalTensor* filter =
      GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  AnetRuntimeEvalTensor* output =
      GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  if (input->type == kAnetRuntimeInt8) {
    const RuntimeShape filter_shape = GetTensorShape(filter);
    const RuntimeShape output_shape = GetTensorShape(output);
    const int filter_dim_count = filter_shape.DimensionsCount();
    const int accum_depth = filter_shape.Dims(filter_dim_count - 1);
    const int output_depth = output_shape.Dims(1);
    if ((accum_depth % 8 == 0) && (output_depth % 4 == 0) &&
        (data->reference_op_data.filter_zero_point == 0)) {
      data->optimizable = 2;
    } else if ((accum_depth % 8 == 0) && (output_depth % 2 == 0) &&
               (data->reference_op_data.filter_zero_point == 0)) {
      data->optimizable = 1;
    } else {
      data->optimizable = 0;
    }
  } else {
    data->optimizable = 0;
  }
}

AnetRuntimeStatus HexagonFullyConnectedOptimizedPrepare(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    HexagonOpDataFullyConnected* data) {
  const AnetRuntimeEvalTensor* filter =
      GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      GetEvalInput(context, node, kFullyConnectedBiasTensor);
  AnetRuntimeEvalTensor* output =
      GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  const RuntimeShape filter_shape = GetTensorShape(filter);
  const RuntimeShape output_shape = GetTensorShape(output);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int batches = output_shape.Dims(0);
  const int output_depth = output_shape.Dims(1);
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);

  int8_t* weights_data = const_cast<int8_t*>(GetTensorData<int8_t>(filter));
  const int32_t* bias_data =
      (bias != nullptr) ? GetTensorData<int32_t>(bias) : nullptr;

  if (bias_data != nullptr) {
    data->converted_bias = const_cast<int32_t*>(bias_data);
  } else {
    data->converted_bias =
        static_cast<int32_t*>(context->AllocatePersistentBuffer(
            context, output_depth * sizeof(int32_t)));
    ANET_RUNTIME_ENSURE(context, data->converted_bias != nullptr);
  }

  HexagonGenerateBias(data->converted_bias, weights_data, bias_data,
                      data->reference_op_data.input_zero_point + 128,
                      output_depth, 1, accum_depth);
  HexagonInterleaveWeightInplace(weights_data, output_depth, accum_depth, 1);

  ANET_RUNTIME_ENSURE_OK(
      context,
      context->RequestScratchBufferInArena(
          context, static_cast<size_t>(batches) * accum_depth * sizeof(uint8_t),
          &data->input_u8_scratch_index));
  ANET_RUNTIME_ENSURE_OK(context, context->RequestScratchBufferInArena(
                                 context,
                                 static_cast<size_t>(batches) * output_depth *
                                     sizeof(int32_t),
                                 &data->output_s32_scratch_index));
  return kAnetRuntimeOk;
}

AnetRuntimeStatus HexagonFullyConnectedOptimizedEvalInt8(
    AnetRuntimeContext* context, const HexagonOpDataFullyConnected& data,
    const AnetRuntimeEvalTensor* input, const AnetRuntimeEvalTensor* filter,
    AnetRuntimeEvalTensor* output) {
  const RuntimeShape filter_shape = GetTensorShape(filter);
  const RuntimeShape output_shape = GetTensorShape(output);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int batches = output_shape.Dims(0);
  const int output_depth = output_shape.Dims(1);
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);

  uint8_t* input_u8_scratch = static_cast<uint8_t*>(
      context->GetScratchBuffer(context, data.input_u8_scratch_index));
  int32_t* output_s32_scratch = static_cast<int32_t*>(
      context->GetScratchBuffer(context, data.output_s32_scratch_index));

  const int8_t* input_data = GetTensorData<int8_t>(input);
  const int8_t* filter_data = GetTensorData<int8_t>(filter);
  int8_t* output_data = GetTensorData<int8_t>(output);

  for (size_t i = 0; i < static_cast<size_t>(batches) * accum_depth; ++i) {
    input_u8_scratch[i] = static_cast<uint8_t>(input_data[i] + 128);
  }

  for (int b = 0; b < batches; ++b) {
    const size_t b_accum_offset = static_cast<size_t>(b) * accum_depth;
    const size_t b_output_offset = static_cast<size_t>(b) * output_depth;
    if (data.optimizable == 1) {
      gemm_s32_s8xu8_Nany_Mmod2_Kmod8(
          filter_data, input_u8_scratch + b_accum_offset,
          output_s32_scratch + b_output_offset, output_depth, 1, accum_depth);
    } else {
      gemm_s32_s8xu8_Nany_Mmod4_Kmod8(
          filter_data, input_u8_scratch + b_accum_offset,
          output_s32_scratch + b_output_offset, output_depth, 1, accum_depth);
    }

    for (int c = 0; c < output_depth; ++c) {
      int32_t acc =
          output_s32_scratch[b_output_offset + c] + data.converted_bias[c];
      acc = MultiplyByQuantizedMultiplier(
          acc, data.reference_op_data.output_multiplier,
          data.reference_op_data.output_shift);
      acc += data.reference_op_data.output_zero_point;
      acc = std::max(acc, data.reference_op_data.output_activation_min);
      acc = std::min(acc, data.reference_op_data.output_activation_max);
      output_data[b_output_offset + c] = static_cast<int8_t>(acc);
    }
  }
  return kAnetRuntimeOk;
}

void* HexagonFullyConnectedInit(AnetRuntimeContext* context, const char* buffer,
                                size_t length) {
  ANET_RUNTIME_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context,
                                           sizeof(HexagonOpDataFullyConnected));
}

AnetRuntimeStatus HexagonFullyConnectedPrepare(AnetRuntimeContext* context,
                                          AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  HexagonOpDataFullyConnected* data =
      static_cast<HexagonOpDataFullyConnected*>(node->user_data);
  const auto* params =
      static_cast<const AnetRuntimeFullyConnectedParams*>(node->builtin_data);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter = micro_context->AllocateTempInputTensor(
      node, kFullyConnectedWeightsTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);
  AnetRuntimeTensor* bias =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedBiasTensor);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(
      node, kFullyConnectedOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_OK(
      context, CalculateOpDataFullyConnected(context, params->activation,
                                             input->type, input, filter, bias,
                                             output, &data->reference_op_data));

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_MSG(context, input->type == filter->type,
                     "Hybrid models are not supported on Antinet micro runtime.");

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  if (bias != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(bias);
  }
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  HexagonFullyConnectedOptimizationEvaluation(context, node, data);

  if (data->optimizable != 0) {
    return HexagonFullyConnectedOptimizedPrepare(context, node, data);
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus HexagonFullyConnectedEvalInt8(AnetRuntimeContext* context,
                                           AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      GetEvalInput(context, node, kFullyConnectedInputTensor);
  const AnetRuntimeEvalTensor* filter =
      GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      GetEvalInput(context, node, kFullyConnectedBiasTensor);
  AnetRuntimeEvalTensor* output =
      GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const HexagonOpDataFullyConnected& data =
      *(static_cast<const HexagonOpDataFullyConnected*>(node->user_data));

  // This kernel only implements the int8 version of the fully_connected kernel.
  ANET_RUNTIME_DCHECK(input->type == kAnetRuntimeInt8);
  ANET_RUNTIME_DCHECK(filter->type == kAnetRuntimeInt8);
  if (bias != nullptr) {
    ANET_RUNTIME_DCHECK(bias->type == kAnetRuntimeInt32);
  }
  ANET_RUNTIME_DCHECK(output->type == kAnetRuntimeInt8);

  if (data.optimizable != 0) {
    return HexagonFullyConnectedOptimizedEvalInt8(context, data, input, filter,
                                                  output);
  } else {
    return EvalQuantizedInt8(context, node, data, input, filter, bias, output);
  }
}

AnetRuntimeStatus HexagonFullyConnectedEval(AnetRuntimeContext* context,
                                       AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  const auto* params =
      static_cast<const AnetRuntimeFullyConnectedParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input =
      GetEvalInput(context, node, kFullyConnectedInputTensor);
  const AnetRuntimeEvalTensor* filter =
      GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      GetEvalInput(context, node, kFullyConnectedBiasTensor);
  AnetRuntimeEvalTensor* output =
      GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);

  // Checks in Prepare ensure input, output and filter types are all the same.
  switch (input->type) {
    case kAnetRuntimeFloat32:
      return EvalFloat(context, node, params->activation, input, filter, bias,
                       output);

    case kAnetRuntimeInt8:
      return HexagonFullyConnectedEvalInt8(context, node);

    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED() {
  return RegisterOp(HexagonFullyConnectedInit, HexagonFullyConnectedPrepare,
                    HexagonFullyConnectedEval);
}

#if defined(HEXAGON)
ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_INT8() {
  return RegisterOp(HexagonFullyConnectedInit, HexagonFullyConnectedPrepare,
                    HexagonFullyConnectedEvalInt8);
}
#endif

const AnetRuntimeEvalTensor*
HexagonLegacyGetEvalInput(const AnetRuntimeContext* context, const AnetRuntimeNode* node, int index) asm(
    "_ZN6anet_runtime5micro12GetEvalInputEPK13AnetRuntimeContextPK10AnetRuntimeNodei");
__attribute__((weak, used)) const AnetRuntimeEvalTensor* HexagonLegacyGetEvalInput(
    const AnetRuntimeContext* context, const AnetRuntimeNode* node, int index) {
  return GetEvalInput(context, node, index);
}

AnetRuntimeEvalTensor*
HexagonLegacyGetEvalOutput(const AnetRuntimeContext* context, const AnetRuntimeNode* node, int index) asm(
    "_ZN6anet_runtime5micro13GetEvalOutputEPK13AnetRuntimeContextPK10AnetRuntimeNodei");
__attribute__((weak, used)) AnetRuntimeEvalTensor* HexagonLegacyGetEvalOutput(
    const AnetRuntimeContext* context, const AnetRuntimeNode* node, int index) {
  return GetEvalOutput(context, node, index);
}

const RuntimeShape
HexagonLegacyGetTensorShape(const AnetRuntimeEvalTensor* tensor) asm(
    "_ZN6anet_runtime5micro14GetTensorShapeEPK16AnetRuntimeEvalTensor");
__attribute__((weak, used)) const RuntimeShape
HexagonLegacyGetTensorShape(const AnetRuntimeEvalTensor* tensor) {
  return GetTensorShape(tensor);
}

}  // namespace micro
}  // namespace anet_runtime
