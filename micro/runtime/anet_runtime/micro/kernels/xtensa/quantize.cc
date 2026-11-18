#include "anet_runtime/micro/kernels/internal/reference/quantize.h"

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/requantize.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/quantize.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
AnetRuntimeStatus EvalXtensa(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  auto* op_data = static_cast<OpDataQuantizeReference*>(node->user_data);

  const AnetRuntimeEvalTensor* input = anet_runtime::micro::GetEvalInput(context, node, 0);
  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, 0);

  switch (input->type) {
    case kAnetRuntimeUInt8: {
      switch (output->type) {
        case kAnetRuntimeInt8: {
          int size = ElementCount(*input->dims);
          reference_ops::Requantize(
              anet_runtime::micro::GetTensorData<uint8_t>(input), size,
              op_data->requantize_output_multiplier,
              op_data->requantize_output_shift, op_data->input_zero_point,
              op_data->quantization_params.zero_point,
              anet_runtime::micro::GetTensorData<int8_t>(output));
          break;
        }

        default:
          MicroPrintf("Input %s, output %s not supported.",
                      AnetRuntimeTypeGetName(input->type),
                      AnetRuntimeTypeGetName(output->type));
          return kAnetRuntimeError;
      }
      break;
    }

    case kAnetRuntimeInt8: {
      switch (output->type) {
        case kAnetRuntimeUInt8: {
          int size = ElementCount(*input->dims);
          reference_ops::Requantize(
              anet_runtime::micro::GetTensorData<int8_t>(input), size,
              op_data->requantize_output_multiplier,
              op_data->requantize_output_shift, op_data->input_zero_point,
              op_data->quantization_params.zero_point,
              anet_runtime::micro::GetTensorData<uint8_t>(output));
          break;
        }

        case kAnetRuntimeInt8: {
          int size = ElementCount(*input->dims);
          int32_t zero_point = op_data->quantization_params.zero_point;
          const int8_t* input_data_ptr;
          int8_t* output_data_ptr;
          input_data_ptr = anet_runtime::micro::GetTensorData<int8_t>(input);
          output_data_ptr = anet_runtime::micro::GetTensorData<int8_t>(output);

          ANET_RUNTIME_ENSURE_EQ(
              context,
              xa_nn_elm_requantize_asym8s_asym8s(
                  output_data_ptr, input_data_ptr, op_data->input_zero_point,
                  zero_point, op_data->requantize_output_shift,
                  op_data->requantize_output_multiplier, size),
              0);
          break;
        }

        case kAnetRuntimeInt16: {
          int size = ElementCount(*input->dims);
          int32_t zero_point = op_data->quantization_params.zero_point;
          reference_ops::Requantize(
              anet_runtime::micro::GetTensorData<int8_t>(input), size,
              op_data->requantize_output_multiplier,
              op_data->requantize_output_shift, op_data->input_zero_point,
              zero_point, anet_runtime::micro::GetTensorData<int16_t>(output));
          break;
        }

        case kAnetRuntimeInt32: {
          int size = ElementCount(*input->dims);
          int32_t zero_point = op_data->quantization_params.zero_point;
          const int8_t* input_data_ptr;
          int32_t* output_data_ptr;
          input_data_ptr = anet_runtime::micro::GetTensorData<int8_t>(input);
          output_data_ptr = anet_runtime::micro::GetTensorData<int32_t>(output);

          ANET_RUNTIME_ENSURE_EQ(
              context,
              xa_nn_elm_requantize_asym8s_asym32s(
                  output_data_ptr, input_data_ptr, op_data->input_zero_point,
                  zero_point, op_data->requantize_output_shift,
                  op_data->requantize_output_multiplier, size),
              0);
          break;
        }

        default: {
          MicroPrintf("Input %s, output %s not supported.",
                      AnetRuntimeTypeGetName(input->type),
                      AnetRuntimeTypeGetName(output->type));
          return kAnetRuntimeError;
        }
      }
      break;
    }

    case kAnetRuntimeInt16: {
      switch (output->type) {
        case kAnetRuntimeInt8: {
          int size = ElementCount(*input->dims);
          ANET_RUNTIME_ENSURE_EQ(context,
                            xa_nn_elm_requantize_asym16s_asym8s(
                                anet_runtime::micro::GetTensorData<int8_t>(output),
                                anet_runtime::micro::GetTensorData<int16_t>(input),
                                op_data->input_zero_point,
                                op_data->quantization_params.zero_point,
                                op_data->requantize_output_shift,
                                op_data->requantize_output_multiplier, size),
                            0);
          break;
        }

        case kAnetRuntimeInt16: {
          int size = ElementCount(*input->dims);
          ANET_RUNTIME_ENSURE_EQ(context,
                            xa_nn_elm_requantize_asym16s_asym16s(
                                anet_runtime::micro::GetTensorData<int16_t>(output),
                                anet_runtime::micro::GetTensorData<int16_t>(input),
                                op_data->input_zero_point,
                                op_data->quantization_params.zero_point,
                                op_data->requantize_output_shift,
                                op_data->requantize_output_multiplier, size),
                            0);
          break;
        }

        case kAnetRuntimeInt32: {
          int size = ElementCount(*input->dims);
          ANET_RUNTIME_ENSURE_EQ(context,
                            xa_nn_elm_requantize_asym16s_asym32s(
                                anet_runtime::micro::GetTensorData<int32_t>(output),
                                anet_runtime::micro::GetTensorData<int16_t>(input),
                                op_data->input_zero_point,
                                op_data->quantization_params.zero_point,
                                op_data->requantize_output_shift,
                                op_data->requantize_output_multiplier, size),
                            0);
          break;
        }

        default: {
          MicroPrintf("Input %s, output %s not supported.",
                      AnetRuntimeTypeGetName(input->type),
                      AnetRuntimeTypeGetName(output->type));
          return kAnetRuntimeError;
        }
      }
      break;
    }

    case kAnetRuntimeInt32: {
      switch (output->type) {
        case kAnetRuntimeInt8: {
          int size = ElementCount(*input->dims);
          reference_ops::Requantize(
              anet_runtime::micro::GetTensorData<int32_t>(input), size,
              op_data->requantize_output_multiplier,
              op_data->requantize_output_shift, op_data->input_zero_point,
              op_data->quantization_params.zero_point,
              anet_runtime::micro::GetTensorData<int8_t>(output));
          break;
        }

        case kAnetRuntimeInt16: {
          int size = ElementCount(*input->dims);
          int32_t zero_point = op_data->quantization_params.zero_point;
          reference_ops::Requantize(
              anet_runtime::micro::GetTensorData<int32_t>(input), size,
              op_data->requantize_output_multiplier,
              op_data->requantize_output_shift, op_data->input_zero_point,
              zero_point, anet_runtime::micro::GetTensorData<int16_t>(output));
          break;
        }

        default: {
          MicroPrintf("Input %s, output %s not supported.",
                      AnetRuntimeTypeGetName(input->type),
                      AnetRuntimeTypeGetName(output->type));
          return kAnetRuntimeError;
        }
      }
      break;
    }

    case kAnetRuntimeFloat32: {
      switch (output->type) {
        case kAnetRuntimeInt8: {
#if HIFI_VFPU
          int size = ElementCount(*input->dims);
          int32_t zero_point = op_data->quantization_params.zero_point;
          const float* input_data_ptr;
          int8_t* output_data_ptr;
          input_data_ptr = anet_runtime::micro::GetTensorData<float>(input);
          output_data_ptr = anet_runtime::micro::GetTensorData<int8_t>(output);

          ANET_RUNTIME_ENSURE_EQ(
              context,
              xa_nn_elm_quantize_f32_asym8s(
                  output_data_ptr, input_data_ptr,
                  static_cast<float>(op_data->quantization_params.scale),
                  zero_point, size),
              0);
#else   // #if HIFI_VFPU
          reference_ops::AffineQuantize(
              op_data->quantization_params,
              anet_runtime::micro::GetTensorShape(input),
              anet_runtime::micro::GetTensorData<float>(input),
              anet_runtime::micro::GetTensorShape(output),
              anet_runtime::micro::GetTensorData<int8_t>(output));
#endif  // #if HIFI_VFPU
          break;
        }

        case kAnetRuntimeInt16: {
#if HIFI_VFPU
          int size = ElementCount(*input->dims);
          int32_t zero_point = op_data->quantization_params.zero_point;
          const float* input_data_ptr;
          int16_t* output_data_ptr;
          input_data_ptr = anet_runtime::micro::GetTensorData<float>(input);
          output_data_ptr = anet_runtime::micro::GetTensorData<int16_t>(output);

          ANET_RUNTIME_ENSURE_EQ(
              context,
              xa_nn_elm_quantize_f32_asym16s(
                  output_data_ptr, input_data_ptr,
                  static_cast<float>(op_data->quantization_params.scale),
                  zero_point, size),
              0);
#else   // #if HIFI_VFPU
          reference_ops::AffineQuantize(
              op_data->quantization_params,
              anet_runtime::micro::GetTensorShape(input),
              anet_runtime::micro::GetTensorData<float>(input),
              anet_runtime::micro::GetTensorShape(output),
              anet_runtime::micro::GetTensorData<int16_t>(output));
#endif  // #if HIFI_VFPU
          break;
        }

        default: {
          MicroPrintf("Input %s, output %s not supported.",
                      AnetRuntimeTypeGetName(input->type),
                      AnetRuntimeTypeGetName(output->type));
          return kAnetRuntimeError;
        }
      }
      break;
    }

    default: {
      MicroPrintf("Input %s, output %s not supported.",
                  AnetRuntimeTypeGetName(input->type),
                  AnetRuntimeTypeGetName(output->type));
      return kAnetRuntimeError;
    }
  }

  return kAnetRuntimeOk;
}
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context,
                                           sizeof(OpDataQuantizeReference));
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  AnetRuntimeTensor* input = micro_context->AllocateTempInputTensor(node, 0);

  auto* op_data = static_cast<OpDataQuantizeReference*>(node->user_data);
  op_data->quantization_params.zero_point = output->params.zero_point;
  op_data->quantization_params.scale =
      static_cast<double>(output->params.scale);

  op_data->input_zero_point = input->params.zero_point;

  double effective_scale = static_cast<double>(input->params.scale) /
                           static_cast<double>(output->params.scale);
  ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(
      effective_scale, &op_data->requantize_output_multiplier,
      &op_data->requantize_output_shift));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
  return EvalXtensa(context, node);
#else
  return EvalQuantizeReference(context, node);
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_QUANTIZE() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
