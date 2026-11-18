#include <limits>

#include "anet_runtime/micro/kernels/internal/reference/pad.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/pad.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
void* PadInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus PadPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
  OpData* data = static_cast<OpData*>(node->user_data);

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
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, paddings->type, kAnetRuntimeInt32);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), NumDimensions(input));

  // On Micro, outputs must be properly sized by the converter.
  // NOTE: This data is only available because the paddings buffer is stored in
  // the flatbuffer:
  ANET_RUNTIME_ENSURE_MSG(context, IsConstantTensor(paddings),
                     "Non-constant >paddings< tensor is not supported");
  const int32_t* paddings_data = GetTensorData<int32_t>(paddings);
  for (int i = 0; i < output->dims->size; i++) {
    ANET_RUNTIME_ENSURE(
        context, paddings_data[i * 2] >= 0 && paddings_data[i * 2 + 1] >= 0);
    const int64_t output_dim = output->dims->data[i];
    const int64_t expected_dim = static_cast<int64_t>(input->dims->data[i]) +
                                 paddings_data[i * 2] +
                                 paddings_data[i * 2 + 1];
    ANET_RUNTIME_ENSURE(context, output_dim == expected_dim);
  }

  // Calculate OpData:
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

  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
