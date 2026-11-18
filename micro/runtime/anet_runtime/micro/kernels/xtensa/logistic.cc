#include "anet_runtime/micro/kernels/logistic.h"

#include <cstddef>
#include <cstdint>
#include <new>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_log.h"

#if defined(USE_HIFI_ACT_TIE)
#include <xtensa/tie/xt_hifi2.h>
#endif  // defined(USE_HIFI_ACT_TIE)

namespace anet_runtime {
namespace micro {
namespace {

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
inline constexpr int kInt8LutEntries = 256;
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)

struct OpDataLogisticXtensa {
  OpDataLogistic reference_op_data;
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  int8_t* sigmoid_lut;
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)
};

void* LogisticInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  void* data =
      context->AllocatePersistentBuffer(context, sizeof(OpDataLogisticXtensa));
  if (data == nullptr) {
    return nullptr;
  }
  return new (data) OpDataLogisticXtensa();
}

AnetRuntimeStatus LogisticPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
  OpDataLogisticXtensa* data =
      static_cast<OpDataLogisticXtensa*>(node->user_data);

  ANET_RUNTIME_ENSURE_OK(context, CalculateArithmeticOpDataLogistic(
                                 context, node, &data->reference_op_data));

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kLogisticInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);

#if defined(USE_HIFI_ACT_TIE) &&                              \
    (defined(AE_SIGMOID16X4) || defined(AE_SIGMOID16X4X2)) && \
    (defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ))
  if (input->type == kAnetRuntimeInt16 &&
      data->reference_op_data.input_multiplier != 0) {
    // Hardware TIE sigmoid expects input scaled by 4096 rather than 3 * 4096.
    double multiplier = static_cast<double>(input->params.scale) * 4096.0;
    data->reference_op_data.input_left_shift = 0;
    while (multiplier <= 32767.0 / 2.0 &&
           data->reference_op_data.input_left_shift <= 30) {
      data->reference_op_data.input_left_shift++;
      multiplier = multiplier * 2.0;
    }
    data->reference_op_data.input_multiplier = static_cast<int32_t>(multiplier);
  }
#endif  // defined(USE_HIFI_ACT_TIE) && ...

  if (input->type == kAnetRuntimeInt8) {
    data->sigmoid_lut = static_cast<int8_t*>(context->AllocatePersistentBuffer(
        context, kInt8LutEntries * sizeof(int8_t)));
    ANET_RUNTIME_ENSURE(context, data->sigmoid_lut != nullptr);
    ANET_RUNTIME_ENSURE_EQ(
        context,
        xa_nn_init_lut_asym8s_sigmoid(
            data->sigmoid_lut, data->reference_op_data.input_zero_point,
            data->reference_op_data.input_range_radius,
            data->reference_op_data.input_multiplier,
            data->reference_op_data.input_left_shift),
        0);
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)

  return kAnetRuntimeOk;
}

AnetRuntimeStatus LogisticEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kLogisticInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kLogisticOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataLogisticXtensa& xtensa_data =
      *static_cast<const OpDataLogisticXtensa*>(node->user_data);
  const OpDataLogistic& data = xtensa_data.reference_op_data;

  switch (input->type) {
    case kAnetRuntimeFloat32: {
#if defined(INCLUDE_FLOAT_OPT) && \
    (defined(HIFI3) || defined(HIFI4) || defined(HIFI5))
      const int flat_size = anet_runtime::micro::GetTensorShape(input).FlatSize();
      int err = xa_nn_vec_sigmoid_f32_f32(
          anet_runtime::micro::GetTensorData<float>(output),
          anet_runtime::micro::GetTensorData<float>(input), flat_size);
      if (err != 0) {
        return kAnetRuntimeError;
      }
#else
      LogisticEvalReference<float>(data, input, output);
#endif  // defined(INCLUDE_FLOAT_OPT) && (defined(HIFI3) || defined(HIFI4) ||
        // defined(HIFI5))
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt8: {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
      const int flat_size = anet_runtime::micro::GetTensorShape(input).FlatSize();
      int err = xa_nn_vec_apply_lut_asym8s_asym8s(
          anet_runtime::micro::GetTensorData<int8_t>(output),
          anet_runtime::micro::GetTensorData<int8_t>(input), xtensa_data.sigmoid_lut,
          kInt8LutEntries, flat_size);
      if (err != 0) {
        return kAnetRuntimeError;
      }
#else
      LogisticEvalReference<int8_t>(data, input, output);
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt16: {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
      const int flat_size = anet_runtime::micro::GetTensorShape(input).FlatSize();
      int err = xa_nn_vec_sigmoid_sym16s_sym16s(
          anet_runtime::micro::GetTensorData<int16_t>(output),
          anet_runtime::micro::GetTensorData<int16_t>(input), data.input_multiplier,
          data.input_left_shift, flat_size);
      if (err != 0) {
        return kAnetRuntimeError;
      }
#else
      LogisticEvalReference<int16_t>(data, input, output);
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
      return kAnetRuntimeOk;
    }
    default: {
      MicroPrintf("Input %s, output %s not supported.",
                  AnetRuntimeTypeGetName(input->type),
                  AnetRuntimeTypeGetName(output->type));
      return kAnetRuntimeError;
    }
  }
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_LOGISTIC() {
  return anet_runtime::micro::RegisterOp(LogisticInit, LogisticPrepare, LogisticEval);
}
}  // namespace micro
}  // namespace anet_runtime
