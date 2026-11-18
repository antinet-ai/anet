#include "anet_runtime/micro/kernels/tanh.h"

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

struct OpDataTanhXtensa {
  OpDataTanh reference_op_data;
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  int8_t* tanh_lut;
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)
};

void* TanhInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  void* data =
      context->AllocatePersistentBuffer(context, sizeof(OpDataTanhXtensa));
  if (data == nullptr) {
    return nullptr;
  }
  return new (data) OpDataTanhXtensa();
}

AnetRuntimeStatus TanhPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
  OpDataTanhXtensa* data = static_cast<OpDataTanhXtensa*>(node->user_data);

  ANET_RUNTIME_ENSURE_OK(context, CalculateArithmeticOpDataTanh(
                                 context, node, &data->reference_op_data));

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kTanhInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);

#if defined(USE_HIFI_ACT_TIE) &&                        \
    (defined(AE_TANH16X4) || defined(AE_TANH16X4X2)) && \
    (defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ))
  if (input->type == kAnetRuntimeInt16 &&
      data->reference_op_data.input_multiplier != 0) {
    // Hardware TIE tanh expects input scaled by 4096 rather than 3 * 4096.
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
    data->tanh_lut = static_cast<int8_t*>(context->AllocatePersistentBuffer(
        context, kInt8LutEntries * sizeof(int8_t)));
    ANET_RUNTIME_ENSURE(context, data->tanh_lut != nullptr);
    ANET_RUNTIME_ENSURE_EQ(
        context,
        xa_nn_init_lut_asym8s_tanh(data->tanh_lut,
                                   data->reference_op_data.input_zero_point,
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

AnetRuntimeStatus TanhEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kTanhInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kTanhOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataTanhXtensa& xtensa_data =
      *static_cast<const OpDataTanhXtensa*>(node->user_data);
  const OpDataTanh& data = xtensa_data.reference_op_data;

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      TanhEvalReference<float>(data, input, output);
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt16: {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
      const int flat_size = anet_runtime::micro::GetTensorShape(input).FlatSize();
      int err = xa_nn_vec_tanh_sym16s_sym16s(
          anet_runtime::micro::GetTensorData<int16_t>(output),
          anet_runtime::micro::GetTensorData<int16_t>(input), data.input_multiplier,
          data.input_left_shift, flat_size);
      if (err != 0) {
        return kAnetRuntimeError;
      }
#else
      TanhEvalReference<int16_t>(data, input, output);
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt8: {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
      const int flat_size = anet_runtime::micro::GetTensorShape(input).FlatSize();
      int err = xa_nn_vec_apply_lut_asym8s_asym8s(
          anet_runtime::micro::GetTensorData<int8_t>(output),
          anet_runtime::micro::GetTensorData<int8_t>(input), xtensa_data.tanh_lut,
          kInt8LutEntries, flat_size);
      if (err != 0) {
        return kAnetRuntimeError;
      }
#else
      TanhEvalReference<int8_t>(data, input, output);
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)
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

ANET_MICRO_RUNTIMERegistration Register_TANH() {
  return anet_runtime::micro::RegisterOp(TanhInit, TanhPrepare, TanhEval);
}

}  // namespace micro
}  // namespace anet_runtime
