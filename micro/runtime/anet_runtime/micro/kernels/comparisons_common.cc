#include <cstddef>
#include <cstdint>
#include <new>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/comparisons.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/comparisons.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

template <typename T, template <typename> class OpFn>
void EvalComparisonNoScaling(const ComparisonParams& params,
                             const RuntimeShape& input1_shape,
                             const AnetRuntimeEvalTensor* input1,
                             const RuntimeShape& input2_shape,
                             const AnetRuntimeEvalTensor* input2,
                             const RuntimeShape& output_shape,
                             bool* output_data, bool requires_broadcast) {
  if (requires_broadcast) {
    reference_ops::BroadcastComparison4DSlowImpl<T, OpFn<T>>(
        params, input1_shape, anet_runtime::micro::GetTensorData<T>(input1),
        input2_shape, anet_runtime::micro::GetTensorData<T>(input2), output_shape,
        output_data);
  } else {
    reference_ops::ComparisonImpl<T, OpFn<T>>(
        params, input1_shape, anet_runtime::micro::GetTensorData<T>(input1),
        input2_shape, anet_runtime::micro::GetTensorData<T>(input2), output_shape,
        output_data);
  }
}

template <typename T, template <typename> class OpFn>
void EvalComparisonWithScaling(const ComparisonParams& params,
                               const RuntimeShape& input1_shape,
                               const AnetRuntimeEvalTensor* input1,
                               const RuntimeShape& input2_shape,
                               const AnetRuntimeEvalTensor* input2,
                               const RuntimeShape& output_shape,
                               bool* output_data, bool requires_broadcast) {
  if (requires_broadcast) {
    reference_ops::BroadcastComparison4DSlowWithScaling<T, OpFn<int32_t>>(
        params, input1_shape, anet_runtime::micro::GetTensorData<T>(input1),
        input2_shape, anet_runtime::micro::GetTensorData<T>(input2), output_shape,
        output_data);
  } else {
    reference_ops::ComparisonWithScaling<T, OpFn<int32_t>>(
        params, input1_shape, anet_runtime::micro::GetTensorData<T>(input1),
        input2_shape, anet_runtime::micro::GetTensorData<T>(input2), output_shape,
        output_data);
  }
}

template <template <typename> class OpFn, bool kAllowBool,
          bool kAllowInt16Quantized>
AnetRuntimeStatus EvalComparisonReference(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const auto* data = static_cast<const OpDataComparisons*>(node->user_data);

  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kComparisonsOutputTensor);

  const RuntimeShape input1_shape = anet_runtime::micro::GetTensorShape(input1);
  const RuntimeShape input2_shape = anet_runtime::micro::GetTensorShape(input2);
  const RuntimeShape output_shape = anet_runtime::micro::GetTensorShape(output);
  bool* output_data = anet_runtime::micro::GetTensorData<bool>(output);

  const bool requires_broadcast =
      !anet_runtime::micro::HaveSameShapes(input1, input2);
  switch (input1->type) {
    case kAnetRuntimeBool:
      if constexpr (kAllowBool) {
        EvalComparisonNoScaling<bool, OpFn>(data->params, input1_shape, input1,
                                            input2_shape, input2, output_shape,
                                            output_data, requires_broadcast);
        return kAnetRuntimeOk;
      }
      break;
    case kAnetRuntimeFloat32:
      EvalComparisonNoScaling<float, OpFn>(data->params, input1_shape, input1,
                                           input2_shape, input2, output_shape,
                                           output_data, requires_broadcast);
      return kAnetRuntimeOk;
    case kAnetRuntimeInt32:
      EvalComparisonNoScaling<int32_t, OpFn>(data->params, input1_shape, input1,
                                             input2_shape, input2, output_shape,
                                             output_data, requires_broadcast);
      return kAnetRuntimeOk;
    case kAnetRuntimeInt64:
      EvalComparisonNoScaling<int64_t, OpFn>(data->params, input1_shape, input1,
                                             input2_shape, input2, output_shape,
                                             output_data, requires_broadcast);
      return kAnetRuntimeOk;
    case kAnetRuntimeInt8:
      EvalComparisonWithScaling<int8_t, OpFn>(
          data->params, input1_shape, input1, input2_shape, input2,
          output_shape, output_data, requires_broadcast);
      return kAnetRuntimeOk;
    case kAnetRuntimeInt16:
      if (!data->is_quantized) {
        EvalComparisonNoScaling<int16_t, OpFn>(
            data->params, input1_shape, input1, input2_shape, input2,
            output_shape, output_data, requires_broadcast);
        return kAnetRuntimeOk;
      }
      if constexpr (kAllowInt16Quantized) {
        EvalComparisonWithScaling<int16_t, OpFn>(
            data->params, input1_shape, input1, input2_shape, input2,
            output_shape, output_data, requires_broadcast);
        return kAnetRuntimeOk;
      }
      break;
    default:
      break;
  }

  MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input1->type),
              input1->type);
  return kAnetRuntimeError;
}

}  // namespace

void* ComparisonsInit(AnetRuntimeContext* context, const char* buffer,
                      size_t length) {
  void* data =
      context->AllocatePersistentBuffer(context, sizeof(OpDataComparisons));
  if (data == nullptr) {
    return nullptr;
  }
  return new (data) OpDataComparisons();
}

AnetRuntimeStatus ComparisonsPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
  auto* data = static_cast<OpDataComparisons*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kComparisonsInputTensor1);
  ANET_RUNTIME_ENSURE(context, input1 != nullptr);
  AnetRuntimeTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kComparisonsInputTensor2);
  ANET_RUNTIME_ENSURE(context, input2 != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kComparisonsOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input1->type, input2->type);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeBool);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckBroadcastOutputShape(context, input1, input2, output));
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  data->is_quantized = (input1->type == kAnetRuntimeInt8) ||
                       (input1->quantization.type != kAnetRuntimeNoQuantization);

  if (input1->type == kAnetRuntimeInt8 ||
      (input1->type == kAnetRuntimeInt16 && data->is_quantized)) {
    const int32_t input1_offset = -input1->params.zero_point;
    const int32_t input2_offset = -input2->params.zero_point;
    constexpr int kLeftShift = 8;

    int32_t input1_multiplier;
    int input1_shift;
    ANET_RUNTIME_ENSURE_STATUS(
        QuantizeMultiplier(static_cast<double>(input1->params.scale),
                           &input1_multiplier, &input1_shift));
    int32_t input2_multiplier;
    int input2_shift;
    ANET_RUNTIME_ENSURE_STATUS(
        QuantizeMultiplier(static_cast<double>(input2->params.scale),
                           &input2_multiplier, &input2_shift));

    data->params.left_shift = kLeftShift;
    data->params.input1_offset = input1_offset;
    data->params.input1_multiplier = input1_multiplier;
    data->params.input1_shift = input1_shift;
    data->params.input2_offset = input2_offset;
    data->params.input2_multiplier = input2_multiplier;
    data->params.input2_shift = input2_shift;
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input1);
  micro_context->DeallocateTempAnetRuntimeTensor(input2);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EqualEvalReference(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return EvalComparisonReference<reference_ops::EqualFn, /*kAllowBool=*/true,
                                 /*kAllowInt16Quantized=*/true>(context, node);
}

AnetRuntimeStatus NotEqualEvalReference(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return EvalComparisonReference<reference_ops::NotEqualFn,
                                 /*kAllowBool=*/true,
                                 /*kAllowInt16Quantized=*/true>(context, node);
}

AnetRuntimeStatus GreaterEvalReference(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return EvalComparisonReference<reference_ops::GreaterFn,
                                 /*kAllowBool=*/false,
                                 /*kAllowInt16Quantized=*/false>(context, node);
}

AnetRuntimeStatus GreaterEqualEvalReference(AnetRuntimeContext* context,
                                       AnetRuntimeNode* node) {
  return EvalComparisonReference<reference_ops::GreaterEqualFn,
                                 /*kAllowBool=*/false,
                                 /*kAllowInt16Quantized=*/false>(context, node);
}

AnetRuntimeStatus LessEvalReference(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return EvalComparisonReference<reference_ops::LessFn, /*kAllowBool=*/false,
                                 /*kAllowInt16Quantized=*/false>(context, node);
}

AnetRuntimeStatus LessEqualEvalReference(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return EvalComparisonReference<reference_ops::LessEqualFn,
                                 /*kAllowBool=*/false,
                                 /*kAllowInt16Quantized=*/false>(context, node);
}

}  // namespace micro
}  // namespace anet_runtime
