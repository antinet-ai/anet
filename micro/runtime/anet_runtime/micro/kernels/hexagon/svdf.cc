#include "anet_runtime/micro/kernels/svdf.h"

#include <math.h>
#include <string.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/activation_utils.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/op_macros.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"
#include "third_party/hexagon/hexagon_anet_micro_runtime_translation_svdf.h"

namespace anet_runtime {
namespace micro {
namespace {

struct HexagonOpDataSvdf {
  struct OpDataSvdf reference_op_data;
  int32_t* converted_bias;
  int input_u8_scratch_index;
  int feature_s32_scratch_index;
  int time_s32_scratch_index;
  int output_s32_scratch_index;
  int optimizable;
};

void HexagonSvdfOptimizationEvaluation(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                       HexagonOpDataSvdf* data) {
  const AnetRuntimeEvalTensor* input = GetEvalInput(context, node, kSvdfInputTensor);
  const AnetRuntimeEvalTensor* weights_feature =
      GetEvalInput(context, node, kSvdfWeightsFeatureTensor);
  const AnetRuntimeEvalTensor* weights_time =
      GetEvalInput(context, node, kSvdfWeightsTimeTensor);

  const int n_input = input->dims->data[1];
  const int n_filter = weights_feature->dims->data[0];
  const int n_memory = weights_time->dims->data[1];

  if (input->type == kAnetRuntimeInt8 && (n_filter % 4 == 0) && (n_input % 8 == 0) &&
      (n_memory % 4 == 0)) {
    data->optimizable = 1;
  } else {
    data->optimizable = 0;
  }
}

AnetRuntimeStatus HexagonSvdfOptimizedPrepare(AnetRuntimeContext* context,
                                         AnetRuntimeNode* node,
                                         HexagonOpDataSvdf* data) {
  const auto* params = static_cast<const AnetRuntimeSVDFParams*>(node->builtin_data);
  const AnetRuntimeEvalTensor* input = GetEvalInput(context, node, kSvdfInputTensor);
  const AnetRuntimeEvalTensor* weights_feature =
      GetEvalInput(context, node, kSvdfWeightsFeatureTensor);

  const int n_rank = params->rank;
  const int n_batch = input->dims->data[0];
  const int n_input = input->dims->data[1];
  const int n_filter = weights_feature->dims->data[0];
  const int n_unit = n_filter / n_rank;

  data->converted_bias = static_cast<int32_t*>(
      context->AllocatePersistentBuffer(context, n_filter * sizeof(int32_t)));
  ANET_RUNTIME_ENSURE(context, data->converted_bias != nullptr);

  int8_t* weights_feature_data =
      const_cast<int8_t*>(GetTensorData<int8_t>(weights_feature));
  HexagonGenerateBias(data->converted_bias, weights_feature_data,
                      /*bias=*/nullptr,
                      data->reference_op_data.input_zero_point + 128, n_filter,
                      1, n_input);
  HexagonInterleaveWeightInplace(weights_feature_data, n_filter, n_input, 1);

  ANET_RUNTIME_ENSURE_OK(
      context,
      context->RequestScratchBufferInArena(
          context, static_cast<size_t>(n_batch) * n_input * sizeof(uint8_t),
          &data->input_u8_scratch_index));
  ANET_RUNTIME_ENSURE_OK(
      context,
      context->RequestScratchBufferInArena(
          context, static_cast<size_t>(n_batch) * n_filter * sizeof(int32_t),
          &data->feature_s32_scratch_index));
  ANET_RUNTIME_ENSURE_OK(
      context,
      context->RequestScratchBufferInArena(
          context, static_cast<size_t>(n_batch) * n_filter * sizeof(int32_t),
          &data->time_s32_scratch_index));
  ANET_RUNTIME_ENSURE_OK(
      context,
      context->RequestScratchBufferInArena(
          context, static_cast<size_t>(n_batch) * n_unit * sizeof(int32_t),
          &data->output_s32_scratch_index));
  return kAnetRuntimeOk;
}

void HexagonSvdfOptimizedEvalInt8(
    AnetRuntimeContext* context, const AnetRuntimeEvalTensor* input_tensor,
    const AnetRuntimeEvalTensor* weights_feature_tensor,
    const AnetRuntimeEvalTensor* weights_time_tensor,
    const AnetRuntimeEvalTensor* bias_tensor, const AnetRuntimeSVDFParams* params,
    AnetRuntimeEvalTensor* activation_state_tensor, AnetRuntimeEvalTensor* output_tensor,
    const HexagonOpDataSvdf& data) {
  const int n_rank = params->rank;
  const int n_batch = input_tensor->dims->data[0];
  const int n_input = input_tensor->dims->data[1];
  const int n_filter = weights_feature_tensor->dims->data[0];
  const int n_unit = n_filter / n_rank;
  const int n_memory = weights_time_tensor->dims->data[1];

  uint8_t* input_u8_scratch = static_cast<uint8_t*>(
      context->GetScratchBuffer(context, data.input_u8_scratch_index));
  int32_t* time_s32_scratch = static_cast<int32_t*>(
      context->GetScratchBuffer(context, data.time_s32_scratch_index));
  int32_t* feature_s32_scratch = static_cast<int32_t*>(
      context->GetScratchBuffer(context, data.feature_s32_scratch_index));
  int32_t* output_s32_scratch = static_cast<int32_t*>(
      context->GetScratchBuffer(context, data.output_s32_scratch_index));

  int16_t* const state_ptr = GetTensorData<int16_t>(activation_state_tensor);
  memmove(state_ptr, state_ptr + 1,
          (static_cast<size_t>(n_batch) * n_filter * n_memory - 1) *
              sizeof(int16_t));

  const int8_t* input_data = GetTensorData<int8_t>(input_tensor);
  for (size_t i = 0; i < static_cast<size_t>(n_batch) * n_input; ++i) {
    input_u8_scratch[i] = static_cast<uint8_t>(input_data[i] + 128);
  }

  const int8_t* weights_feature_data =
      GetTensorData<int8_t>(weights_feature_tensor);
  const int32_t state_max = std::numeric_limits<int16_t>::max();
  const int32_t state_min = std::numeric_limits<int16_t>::min();
  for (int b = 0; b < n_batch; ++b) {
    const size_t b_input_offset = static_cast<size_t>(b) * n_input;
    const size_t b_filter_offset = static_cast<size_t>(b) * n_filter;
    gemm_s32_s8xu8_Nany_Mmod4_Kmod8(
        weights_feature_data, input_u8_scratch + b_input_offset,
        feature_s32_scratch + b_filter_offset, n_filter, 1, n_input);

    int16_t* result_in_batch = state_ptr +
                               static_cast<size_t>(b) * n_memory * n_filter +
                               (n_memory - 1);
    for (int r = 0; r < n_filter; ++r) {
      int32_t dot_prod =
          feature_s32_scratch[b_filter_offset + r] + data.converted_bias[r];
      dot_prod = MultiplyByQuantizedMultiplier(
          dot_prod, data.reference_op_data.effective_scale_1_a,
          data.reference_op_data.effective_scale_1_b);
      dot_prod = std::min(std::max(state_min, dot_prod), state_max);
      *result_in_batch = static_cast<int16_t>(dot_prod);
      result_in_batch += n_memory;
    }
  }

  const int16_t* weights_time_data =
      GetTensorData<int16_t>(weights_time_tensor);
  for (int b = 0; b < n_batch; ++b) {
    rowinner_s32_s16xs16_Mmod2_Nmod4(
        weights_time_data,
        state_ptr + static_cast<size_t>(b) * n_memory * n_filter,
        time_s32_scratch + static_cast<size_t>(b) * n_filter, n_filter,
        n_memory);
  }

  if (bias_tensor != nullptr) {
    const int32_t* bias_data = GetTensorData<int32_t>(bias_tensor);
    for (int i = 0; i < n_batch; ++i) {
      int32_t* output_ptr =
          output_s32_scratch + static_cast<size_t>(i) * n_unit;
      for (int j = 0; j < n_unit; ++j) {
        *output_ptr++ = bias_data[j];
      }
    }
  } else {
    memset(output_s32_scratch, 0,
           static_cast<size_t>(n_batch) * n_unit * sizeof(int32_t));
  }

  for (int b = 0; b < n_batch; ++b) {
    int32_t* output_temp_ptr =
        output_s32_scratch + static_cast<size_t>(b) * n_unit;
    int32_t* scratch_ptr_batch =
        time_s32_scratch + static_cast<size_t>(b) * n_filter;
    for (int i = 0; i < n_unit; ++i) {
      for (int j = 0; j < n_rank; ++j) {
        output_temp_ptr[i] += *scratch_ptr_batch++;
      }
    }
  }

  const int32_t output_max = std::numeric_limits<int8_t>::max();
  const int32_t output_min = std::numeric_limits<int8_t>::min();
  int8_t* output_data = GetTensorData<int8_t>(output_tensor);
  for (size_t i = 0; i < static_cast<size_t>(n_batch) * n_unit; ++i) {
    int32_t x1 = output_s32_scratch[i];
    int32_t x2 = MultiplyByQuantizedMultiplier(
        x1, data.reference_op_data.effective_scale_2_a,
        data.reference_op_data.effective_scale_2_b);
    int32_t x3 = x2 + data.reference_op_data.output_zero_point;
    int32_t x4 = std::min(std::max(output_min, x3), output_max);
    output_data[i] = static_cast<int8_t>(x4);
  }
}

AnetRuntimeStatus HexagonSvdfEvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<AnetRuntimeSVDFParams*>(node->builtin_data);
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const HexagonOpDataSvdf& data =
      *(static_cast<const HexagonOpDataSvdf*>(node->user_data));

  const AnetRuntimeEvalTensor* input = GetEvalInput(context, node, kSvdfInputTensor);
  const AnetRuntimeEvalTensor* weights_feature =
      GetEvalInput(context, node, kSvdfWeightsFeatureTensor);
  const AnetRuntimeEvalTensor* weights_time =
      GetEvalInput(context, node, kSvdfWeightsTimeTensor);
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 5) ? GetEvalInput(context, node, kSvdfBiasTensor)
                             : nullptr;
  AnetRuntimeEvalTensor* activation_state =
      GetMutableEvalInput(context, node, kSvdfInputActivationStateTensor);
  AnetRuntimeEvalTensor* output = GetEvalOutput(context, node, kSvdfOutputTensor);

  if (data.optimizable != 0) {
    HexagonSvdfOptimizedEvalInt8(context, input, weights_feature, weights_time,
                                 bias, params, activation_state, output, data);
  } else {
    EvalInt16SvdfReference(context, node, input, weights_feature, weights_time,
                           bias, params, activation_state, output,
                           data.reference_op_data);
  }
  return kAnetRuntimeOk;
}

void* HexagonSvdfInit(AnetRuntimeContext* context, const char* buffer,
                      size_t length) {
  ANET_RUNTIME_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(HexagonOpDataSvdf));
}

AnetRuntimeStatus HexagonSvdfPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  AnetRuntimeStatus prepare_status = PrepareSvdf(context, node);
  if (prepare_status != kAnetRuntimeOk) {
    return prepare_status;
  }

  HexagonOpDataSvdf* data = static_cast<HexagonOpDataSvdf*>(node->user_data);
  HexagonSvdfOptimizationEvaluation(context, node, data);

  if (data->optimizable != 0) {
    ANET_RUNTIME_ENSURE_OK(context,
                      HexagonSvdfOptimizedPrepare(context, node, data));
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus SvdfEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<AnetRuntimeSVDFParams*>(node->builtin_data);
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const HexagonOpDataSvdf& data =
      *(static_cast<const HexagonOpDataSvdf*>(node->user_data));

  const AnetRuntimeEvalTensor* input = GetEvalInput(context, node, kSvdfInputTensor);
  const AnetRuntimeEvalTensor* weights_feature =
      GetEvalInput(context, node, kSvdfWeightsFeatureTensor);
  const AnetRuntimeEvalTensor* weights_time =
      GetEvalInput(context, node, kSvdfWeightsTimeTensor);
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 5) ? GetEvalInput(context, node, kSvdfBiasTensor)
                             : nullptr;
  AnetRuntimeEvalTensor* activation_state =
      GetMutableEvalInput(context, node, kSvdfInputActivationStateTensor);
  AnetRuntimeEvalTensor* output = GetEvalOutput(context, node, kSvdfOutputTensor);

  switch (weights_feature->type) {
    case kAnetRuntimeFloat32: {
      EvalFloatSvdfReference(context, node, input, weights_feature,
                             weights_time, bias, params,
                             data.reference_op_data.scratch_tensor_index,
                             activation_state, output);
      return kAnetRuntimeOk;
    }

    case kAnetRuntimeInt8: {
      return HexagonSvdfEvalInt8(context, node);
    }

    default:
      MicroPrintf("Type %s not currently supported.",
                  AnetRuntimeTypeGetName(weights_feature->type));
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SVDF() {
  return RegisterOp(HexagonSvdfInit, HexagonSvdfPrepare, SvdfEval);
}

#if defined(HEXAGON)
ANET_MICRO_RUNTIMERegistration Register_SVDF_INT8() {
  return RegisterOp(HexagonSvdfInit, HexagonSvdfPrepare, HexagonSvdfEvalInt8);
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

AnetRuntimeEvalTensor*
HexagonLegacyGetMutableEvalInput(const AnetRuntimeContext* context, const AnetRuntimeNode* node, int index) asm(
    "_ZN6anet_runtime5micro19GetMutableEvalInputEPK13AnetRuntimeContextPK10AnetRuntimeNodei");
__attribute__((weak, used)) AnetRuntimeEvalTensor* HexagonLegacyGetMutableEvalInput(
    const AnetRuntimeContext* context, const AnetRuntimeNode* node, int index) {
  return GetMutableEvalInput(context, node, index);
}

}  // namespace micro
}  // namespace anet_runtime
