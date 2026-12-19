// Espressif variant: int8 logistic through a reference-built 256-entry
// lookup table, dual-core split. Same arithmetic as the reference kernel (bit-exact).
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/logistic.h"

#include "anet_runtime/micro/kernels/esp_nn/esp_nn_dual_core.h"

#include "anet_runtime/micro/c/builtin_op_data.h"
#include "anet_runtime/micro/c/common.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/logistic.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/op_macros.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/logistic.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

#if ESP_NN
struct OpDataLogisticLut {
  OpDataLogistic base;  // must stay first: shared Prepare writes through it
  int8_t lut[256];
  bool lut_valid;
};
#endif

void* LogisticInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  ANET_RUNTIME_DCHECK(context->AllocatePersistentBuffer != nullptr);
#if ESP_NN
  return context->AllocatePersistentBuffer(context, sizeof(OpDataLogisticLut));
#else
  return context->AllocatePersistentBuffer(context, sizeof(OpDataLogistic));
#endif
}

AnetRuntimeStatus LogisticEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kLogisticInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kLogisticOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  OpDataLogistic* data = static_cast<OpDataLogistic*>(node->user_data);

  if (input->type == kAnetRuntimeFloat32) {
    switch (output->type) {
      case kAnetRuntimeFloat32: {
        reference_ops::Logistic(anet_runtime::micro::GetTensorShape(input),
                                anet_runtime::micro::GetTensorData<float>(input),
                                anet_runtime::micro::GetTensorShape(output),
                                anet_runtime::micro::GetTensorData<float>(output));
        return kAnetRuntimeOk;
      }
      default:
        MicroPrintf("Input %s, output %s not supported.",
                    AnetRuntimeTypeGetName(input->type),
                    AnetRuntimeTypeGetName(output->type));
        return kAnetRuntimeError;
    }
  } else if (input->type == kAnetRuntimeInt16) {
    switch (output->type) {
      case kAnetRuntimeInt16: {
        reference_integer_ops::Logistic(
            data->input_multiplier, data->input_left_shift,
            NumElements(input->dims),
            anet_runtime::micro::GetTensorData<int16_t>(input),
            anet_runtime::micro::GetTensorData<int16_t>(output));
        return kAnetRuntimeOk;
      }
      default:
        MicroPrintf("Input %s, output %s not supported.",
                    AnetRuntimeTypeGetName(input->type),
                    AnetRuntimeTypeGetName(output->type));
        return kAnetRuntimeError;
    }
  } else if (input->type == kAnetRuntimeInt8) {
    switch (output->type) {
      case kAnetRuntimeInt8: {
#if ESP_NN
        // Persistent 256-entry LUT built in Prepare from the untouched
        // reference (bit-exact); the hot loop is one byte lookup per element,
        // split across both cores only when the tensor is large enough for
        // the dispatch overhead to vanish.
        const OpDataLogisticLut* d =
            static_cast<const OpDataLogisticLut*>(node->user_data);
        const int32_t count = NumElements(input->dims);
        if (d->lut_valid) {
          const int8_t* lut = d->lut;
          const int8_t* in_data = anet_runtime::micro::GetTensorData<int8_t>(input);
          int8_t* out_data = anet_runtime::micro::GetTensorData<int8_t>(output);
          struct LutJob {
            const int8_t* lut;
            const int8_t* in;
            int8_t* out;
            int32_t count;
            static void Run(void* p) {
              const LutJob* j = static_cast<const LutJob*>(p);
              // Bias the table pointer so the index is the raw signed byte
              // (in + 128 disappears), and unroll: the lookups are
              // independent, letting loads pipeline.
              const int8_t* lut128 = j->lut + 128;
              const int8_t* in = j->in;
              int8_t* out = j->out;
              int32_t n = j->count;
              for (; n >= 8; n -= 8, in += 8, out += 8) {
                out[0] = lut128[in[0]];
                out[1] = lut128[in[1]];
                out[2] = lut128[in[2]];
                out[3] = lut128[in[3]];
                out[4] = lut128[in[4]];
                out[5] = lut128[in[5]];
                out[6] = lut128[in[6]];
                out[7] = lut128[in[7]];
              }
              for (; n > 0; --n) {
                *out++ = lut128[*in++];
              }
            }
          };
#ifdef ESP_NN_HAVE_MULTICORE
          if (count >= 32768 && EspNnDualCoreBegin()) {
            const int32_t half = count / 2;
            LutJob wjob = {lut, in_data, out_data, half};
            if (esp_nn_dual_core_run(LutJob::Run, &wjob)) {
              LutJob rest = {lut, in_data + half, out_data + half,
                             count - half};
              LutJob::Run(&rest);
              esp_nn_dual_core_wait();
              EspNnDualCoreEnd();
              return kAnetRuntimeOk;
            }
            EspNnDualCoreEnd();
          }
#endif  // ESP_NN_HAVE_MULTICORE
          LutJob job = {lut, in_data, out_data, count};
          LutJob::Run(&job);
          return kAnetRuntimeOk;
        }
#endif
        reference_integer_ops::Logistic(
            data->input_zero_point, data->input_range_radius,
            data->input_multiplier, data->input_left_shift,
            NumElements(input->dims),
            anet_runtime::micro::GetTensorData<int8_t>(input),
            anet_runtime::micro::GetTensorData<int8_t>(output));
        return kAnetRuntimeOk;
      }
      default:
        MicroPrintf("Input %s, output %s not supported.",
                    AnetRuntimeTypeGetName(input->type),
                    AnetRuntimeTypeGetName(output->type));
        return kAnetRuntimeError;
    }
  } else {
    // TODO(b/141211002): Also support other data types once we have supported
    // temporary tensors in ANET_MICRO_RUNTIME.
    MicroPrintf("Input %s, output %s not supported.",
                AnetRuntimeTypeGetName(input->type),
                AnetRuntimeTypeGetName(output->type));
    return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus LogisticPrepareLut(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  AnetRuntimeStatus status = LogisticPrepareReference(context, node);
#if ESP_NN
  if (status != kAnetRuntimeOk) {
    return status;
  }
  OpDataLogisticLut* d = static_cast<OpDataLogisticLut*>(node->user_data);
  d->lut_valid = false;
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  if (input != nullptr && input->type == kAnetRuntimeInt8) {
    int8_t lut_in[256];
    for (int i = 0; i < 256; ++i) {
      lut_in[i] = (int8_t)(i - 128);
    }
    reference_integer_ops::Logistic(d->base.input_zero_point,
                                    d->base.input_range_radius,
                                    d->base.input_multiplier,
                                    d->base.input_left_shift, 256, lut_in,
                                    d->lut);
    d->lut_valid = true;
  }
  if (input != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(input);
  }
#endif
  return status;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_LOGISTIC() {
  return anet_runtime::micro::RegisterOp(LogisticInit, LogisticPrepareLut,
                                   LogisticEval);
}
}  // namespace micro
}  // namespace anet_runtime
