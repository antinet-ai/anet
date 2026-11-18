#include "anet_runtime/micro/kernels/internal/reference/pad.h"

#include <string.h>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_pad.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
#if !defined(VISION_P6)
  return context->AllocatePersistentBuffer(context, sizeof(OpDataPad));
#else
  void* data =
      context->AllocatePersistentBuffer(context, sizeof(XtensaPadData));
  if (InitXtensaContext()) {
    return nullptr;
  }
  return data;
#endif  // defined(VISION_P6)
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
#if defined(VISION_P6)
  XtensaPadData* op_data_xtensa = static_cast<XtensaPadData*>(node->user_data);
  OpDataPad* data = &op_data_xtensa->reference_op_data;
#else
  OpDataPad* data = static_cast<OpDataPad*>(node->user_data);
#endif

  ANET_RUNTIME_ENSURE(context, NumInputs(node) == 2 || NumInputs(node) == 3);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, /*index=*/0);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* paddings =
      micro_context->AllocateTempInputTensor(node, /*index=*/1);
  ANET_RUNTIME_ENSURE(context, paddings != nullptr);
  AnetRuntimeTensor* constant_values =
      NumInputs(node) == 3
          ? micro_context->AllocateTempInputTensor(node, /*index=*/2)
          : nullptr;
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, /*index=*/0);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);

  // Current implementations rely on the inputs being <= 4D.
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) <=
                              reference_ops::PadKernelMaxDimensionCount());

  if (constant_values != nullptr) {
    ANET_RUNTIME_ENSURE_EQ(context, input->type, constant_values->type);
    // Ensure that constant_values is a scalar.
    ANET_RUNTIME_ENSURE_EQ(context, NumElements(constant_values), 1);
  }

  // There must be a pair of paddings for each output dimension.
  ANET_RUNTIME_ENSURE_EQ(context, GetTensorShape(paddings).FlatSize(),
                    output->dims->size * 2);

  // On Micro, outputs must be properly sized by the converter.
  // NOTE: This data is only available because the paddings buffer is stored in
  // the flatbuffer:
  ANET_RUNTIME_ENSURE_MSG(context, IsConstantTensor(paddings),
                     "Non-constant >paddings< tensor is not supported");
  const int32_t* paddings_data = GetTensorData<int32_t>(paddings);
  for (int i = 0; i < output->dims->size; i++) {
    int output_dim = output->dims->data[i];
    int expected_dim =
        input->dims->data[i] + paddings_data[i * 2] + paddings_data[i * 2 + 1];
    ANET_RUNTIME_ENSURE_EQ(context, output_dim, expected_dim);
  }

  // Calculate OpDataPad:
  data->params.resizing_category = ResizingCategory::kGenericResize;
  const int paddings_total = GetTensorShape(paddings).FlatSize();
  if (paddings_total == 8 && (paddings_data[0] == 0 && paddings_data[1] == 0) &&
      (paddings_data[6] == 0 && paddings_data[7] == 0)) {
    data->params.resizing_category = ResizingCategory::kImageStyle;
  }

  const int num_input_dimensions = NumDimensions(input);
  data->params.left_padding_count = num_input_dimensions;
  data->params.right_padding_count = num_input_dimensions;

  for (int idx = num_input_dimensions - 1; idx >= 0; --idx) {
    data->params.left_padding[idx] = paddings_data[idx * 2];
    data->params.right_padding[idx] = paddings_data[idx * 2 + 1];
  }

  if (input->type == kAnetRuntimeInt8) {
    if (constant_values == nullptr) {
      // Quantized Pad requires that 0 is represented in the quantized
      // range.
      ANET_RUNTIME_ENSURE(context, output->params.zero_point >=
                                  std::numeric_limits<int8_t>::min());
      ANET_RUNTIME_ENSURE(context, output->params.zero_point <=
                                  std::numeric_limits<int8_t>::max());
    } else {
      // Quantized Pad requires that 'constant_values' is represented in the
      // same quantized range as the input and output tensors.
      ANET_RUNTIME_ENSURE_EQ(context, output->params.zero_point,
                        constant_values->params.zero_point);
      ANET_RUNTIME_ENSURE_EQ(context, static_cast<double>(output->params.scale),
                        static_cast<double>(constant_values->params.scale));
    }
    data->output_zero_point = output->params.zero_point;
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(paddings);
  if (constant_values != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(constant_values);
  }
  micro_context->DeallocateTempAnetRuntimeTensor(output);
#if defined(VISION_P6)
  ANET_RUNTIME_ENSURE_OK(context, PadPrepareVision(context, node));
#endif  // VISION_P6

  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
#if defined(VISION_P6)
  XtensaPadData* op_data_xtensa = static_cast<XtensaPadData*>(node->user_data);
  OpDataPad* data = &op_data_xtensa->reference_op_data;
#else
  OpDataPad* data = static_cast<OpDataPad*>(node->user_data);
#endif

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, /*index=*/0);
  const AnetRuntimeEvalTensor* constant_values =
      NumInputs(node) == 3
          ? anet_runtime::micro::GetEvalInput(context, node, /*index=*/2)
          : nullptr;
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, /*index=*/0);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      float pad_value =
          constant_values == nullptr
              ? 0.f
              : *anet_runtime::micro::GetTensorData<float>(constant_values);
      if (data->params.resizing_category == ResizingCategory::kImageStyle) {
        reference_ops::PadImageStyle(
            data->params, anet_runtime::micro::GetTensorShape(input),
            anet_runtime::micro::GetTensorData<float>(input), &pad_value,
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<float>(output));
      } else {
        reference_ops::Pad(data->params, anet_runtime::micro::GetTensorShape(input),
                           anet_runtime::micro::GetTensorData<float>(input),
                           &pad_value, anet_runtime::micro::GetTensorShape(output),
                           anet_runtime::micro::GetTensorData<float>(output));
      }
    } break;
    case kAnetRuntimeInt8: {
#if defined(VISION_P6)
      PadEvalVision(*op_data_xtensa, input, output);
#else
      int8_t pad_value;
      if (constant_values == nullptr) {
        pad_value = static_cast<uint8_t>(data->output_zero_point);
      } else {
        pad_value = *anet_runtime::micro::GetTensorData<int8_t>(constant_values);
      }
      if (data->params.resizing_category == ResizingCategory::kImageStyle) {
        reference_ops::PadImageStyle(
            data->params, anet_runtime::micro::GetTensorShape(input),
            anet_runtime::micro::GetTensorData<int8_t>(input), &pad_value,
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int8_t>(output));
      } else {
        reference_ops::Pad(data->params, anet_runtime::micro::GetTensorShape(input),
                           anet_runtime::micro::GetTensorData<int8_t>(input),
                           &pad_value, anet_runtime::micro::GetTensorShape(output),
                           anet_runtime::micro::GetTensorData<int8_t>(output));
      }
#endif
    } break;
    case kAnetRuntimeInt16: {
      int16_t pad_value =
          constant_values == nullptr
              ? 0
              : *anet_runtime::micro::GetTensorData<int16_t>(constant_values);
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      /* NNLib currently only supports up to 4D input tensors */
      if (anet_runtime::micro::GetTensorShape(input).DimensionsCount() == 4) {
        const AnetRuntimeEvalTensor* paddings =
            anet_runtime::micro::GetEvalInput(context, node, /*index=*/1);
        int32_t err = xa_nn_pad_16_16(
            anet_runtime::micro::GetTensorData<int16_t>(output),
            anet_runtime::micro::GetTensorShape(output).DimsData(),
            anet_runtime::micro::GetTensorData<int16_t>(input),
            anet_runtime::micro::GetTensorShape(input).DimsData(),
            anet_runtime::micro::GetTensorData<int32_t>(paddings),
            anet_runtime::micro::GetTensorShape(paddings).DimsData(),
            anet_runtime::micro::GetTensorShape(output).DimensionsCount(),
            anet_runtime::micro::GetTensorShape(input).DimensionsCount(),
            anet_runtime::micro::GetTensorShape(paddings).DimensionsCount(),
            pad_value);
        if (err != 0) return kAnetRuntimeError;
      } else {
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
        reference_ops::Pad(data->params, anet_runtime::micro::GetTensorShape(input),
                           anet_runtime::micro::GetTensorData<int16_t>(input),
                           &pad_value, anet_runtime::micro::GetTensorShape(output),
                           anet_runtime::micro::GetTensorData<int16_t>(output));
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      }
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
    } break;
    case kAnetRuntimeInt32: {
      int32_t pad_value =
          constant_values == nullptr
              ? 0
              : *anet_runtime::micro::GetTensorData<int32_t>(constant_values);
      reference_ops::Pad(data->params, anet_runtime::micro::GetTensorShape(input),
                         anet_runtime::micro::GetTensorData<int32_t>(input),
                         &pad_value, anet_runtime::micro::GetTensorShape(output),
                         anet_runtime::micro::GetTensorData<int32_t>(output));
    } break;
    default:

      MicroPrintf("Type %s not currently supported by Pad.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_PAD() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);
}

// Also register Pad as PadV2.
ANET_MICRO_RUNTIMERegistration Register_PADV2() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
