#include "anet_runtime/micro/kernels/mul.h"

#include "anet_runtime/micro/c/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/mul.h"
#include "anet_runtime/micro/kernels/internal/reference/mul.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_log.h"

#if ESP_NN
#include <esp_nn.h>
#endif
#include "anet_runtime/micro/kernels/esp_nn/esp_nn_dual_core.h"

#include <esp_timer.h>

long long mul_total_time = 0;

namespace anet_runtime {
namespace micro {
#if ESP_NN
void MulEvalQuantized(AnetRuntimeContext* context, AnetRuntimeNode* node,
                      const OpDataMul* data, const AnetRuntimeEvalTensor* input1,
                      const AnetRuntimeEvalTensor* input2,
                      AnetRuntimeEvalTensor* output) {
  anet_runtime::micro::ArithmeticParams op_params = {};
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;
  op_params.float_activation_max = data->output_activation_max_f32;
  op_params.input1_offset = -data->input1_zero_point;
  op_params.input2_offset = -data->input2_zero_point;
  op_params.output_offset = data->output_zero_point;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;

  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      anet_runtime::micro::GetTensorShape(input1),
      anet_runtime::micro::GetTensorShape(input2), &op_params);

  if (need_broadcast) {
    // Channel-vector broadcast (e.g. squeeze-excite gating):
    // [N,H,W,C] * [1,..,1,C]. esp-nn's channel-broadcast kernel does the
    // per-element arithmetic of BroadcastMul4DSlow (bit-exact). The rows are
    // split across both cores when available.
    const RuntimeShape sh1 = anet_runtime::micro::GetTensorShape(input1);
    const RuntimeShape sh2 = anet_runtime::micro::GetTensorShape(input2);
    const RuntimeShape sho = anet_runtime::micro::GetTensorShape(output);
    const int8_t* d1 = anet_runtime::micro::GetTensorData<int8_t>(input1);
    const int8_t* d2 = anet_runtime::micro::GetTensorData<int8_t>(input2);
    // The fast path multiplies element i by vec[i % C]: only right when the
    // smaller operand runs along the last (channel) axis, not merely has C
    // elements (e.g. [1,8,1,1] against [1,8,8,8] is a per-row scale).
    const int out_ch = sho.Dims(sho.DimensionsCount() - 1);
    const bool vec_is_2 = (sh2.FlatSize() == out_ch) &&
                          (sh2.DimensionsCount() > 0) &&
                          (sh2.Dims(sh2.DimensionsCount() - 1) == out_ch) &&
                          (sh1.FlatSize() == sho.FlatSize());
    const bool vec_is_1 = (sh1.FlatSize() == out_ch) &&
                          (sh1.DimensionsCount() > 0) &&
                          (sh1.Dims(sh1.DimensionsCount() - 1) == out_ch) &&
                          (sh2.FlatSize() == sho.FlatSize());
    if (vec_is_2 || vec_is_1) {
      const int8_t* big = vec_is_2 ? d1 : d2;
      const int8_t* vec = vec_is_2 ? d2 : d1;
      const int32_t big_off = vec_is_2 ? op_params.input1_offset : op_params.input2_offset;
      const int32_t vec_off = vec_is_2 ? op_params.input2_offset : op_params.input1_offset;
      const int ch = sho.Dims(sho.DimensionsCount() - 1);
      const int positions = sho.FlatSize() / ch;
      int8_t* out_data = anet_runtime::micro::GetTensorData<int8_t>(output);
      struct BcastMulJob {
        const int8_t *big, *vec;
        int8_t* out;
        int positions, ch;
        int32_t big_off, vec_off, out_off, out_mult, out_shift, act_min, act_max;
        static void Run(void* p) {
          const BcastMulJob* j = static_cast<const BcastMulJob*>(p);
          esp_nn_mul_broadcast_channel_s8(j->big, j->vec, j->big_off, j->vec_off,
                                          j->out, j->out_off, j->out_mult,
                                          j->out_shift, j->act_min, j->act_max,
                                          j->positions, j->ch);
        }
      };
      BcastMulJob job = {big, vec, out_data, positions, ch,
                         big_off, vec_off, op_params.output_offset,
                         op_params.output_multiplier, op_params.output_shift,
                         op_params.quantized_activation_min,
                         op_params.quantized_activation_max};
#ifdef ESP_NN_HAVE_MULTICORE
      if (positions * ch >= 8192 && EspNnDualCoreBegin()) {
        const int p0 = positions / 2;
        BcastMulJob wjob = job;
        wjob.positions = p0;
        if (esp_nn_dual_core_run(BcastMulJob::Run, &wjob)) {
          BcastMulJob rest = job;
          rest.big += p0 * ch;
          rest.out += p0 * ch;
          rest.positions = positions - p0;
          BcastMulJob::Run(&rest);
          esp_nn_dual_core_wait();
          EspNnDualCoreEnd();
          return;
        }
        EspNnDualCoreEnd();
      }
#endif  // ESP_NN_HAVE_MULTICORE
      BcastMulJob::Run(&job);
      return;
    }
    reference_integer_ops::BroadcastMul4DSlow(
        op_params, anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorData<int8_t>(input1),
        anet_runtime::micro::GetTensorShape(input2),
        anet_runtime::micro::GetTensorData<int8_t>(input2),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int8_t>(output));
  } else {
    const int8_t *input1_data = anet_runtime::micro::GetTensorData<int8_t>(input1);
    const int8_t *input2_data = anet_runtime::micro::GetTensorData<int8_t>(input2);
    int8_t *out_data = anet_runtime::micro::GetTensorData<int8_t>(output);

    esp_nn_mul_elementwise_s8(input1_data, input2_data, op_params.input1_offset,
                              op_params.input2_offset, out_data, op_params.output_offset,
                              op_params.output_multiplier, op_params.output_shift,
                              op_params.quantized_activation_min, op_params.quantized_activation_max,
                              MatchingElementsSize(anet_runtime::micro::GetTensorShape(input1),
                                                    anet_runtime::micro::GetTensorShape(input2),
                                                    anet_runtime::micro::GetTensorShape(output)));
  }
}
#endif

AnetRuntimeStatus MulEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimeMulParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataMul* data = static_cast<const OpDataMul*>(node->user_data);

  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kMulInput2Tensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kMulOutputTensor);

  long long start_time = esp_timer_get_time();
  switch (input1->type) {
    case kAnetRuntimeInt8:
#if ESP_NN
      MulEvalQuantized(context, node, data, input1, input2, output);
#else
      EvalMulQuantizedReference(context, node, data, input1, input2, output);
#endif
      break;
    case kAnetRuntimeInt16:
    case kAnetRuntimeInt32:
      EvalMulQuantizedReference(context, node, data, input1, input2, output);
      break;
    case kAnetRuntimeFloat32:
      EvalMulFloatReference(context, node, params, data, input1, input2,
                            output);
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(input1->type), input1->type);
      return kAnetRuntimeError;
  }
  mul_total_time += esp_timer_get_time() - start_time;
  return kAnetRuntimeOk;
}

ANET_MICRO_RUNTIMERegistration Register_MUL() {
  return anet_runtime::micro::RegisterOp(MulInit, MulPrepare, MulEval);
}

}  // namespace micro
}  // namespace anet_runtime
