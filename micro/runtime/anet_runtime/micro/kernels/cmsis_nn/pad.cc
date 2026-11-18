#include "anet_runtime/micro/kernels/internal/reference/pad.h"

#include <limits>

#include "arm_nn_types.h"
#include "arm_nnfunctions.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/pad.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus PadEvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData* data = static_cast<const OpData*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, /*index=*/0);
  const AnetRuntimeEvalTensor* constant_values =
      NumInputs(node) == 3
          ? anet_runtime::micro::GetEvalInput(context, node, /*index=*/2)
          : nullptr;
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, /*index=*/0);

  int8_t pad_value;
  if (constant_values == nullptr) {
    pad_value = static_cast<uint8_t>(data->output_zero_point);
  } else {
    pad_value = *anet_runtime::micro::GetTensorData<int8_t>(constant_values);
  }
  const int8_t* input_ptr = anet_runtime::micro::GetTensorData<int8_t>(input);
  int8_t* output_ptr = anet_runtime::micro::GetTensorData<int8_t>(output);

  const RuntimeShape d = anet_runtime::micro::GetTensorShape(input);
  const int rank = d.DimensionsCount();

  cmsis_nn_dims input_size = {
      rank >= 4 ? d.Dims(rank - 4) : 1, rank >= 3 ? d.Dims(rank - 3) : 1,
      rank >= 2 ? d.Dims(rank - 2) : 1, rank >= 1 ? d.Dims(rank - 1) : 1};

  const PadParams p = data->params;
  cmsis_nn_dims pre_pad = {rank >= 4 ? p.left_padding[rank - 4] : 0,
                           rank >= 3 ? p.left_padding[rank - 3] : 0,
                           rank >= 2 ? p.left_padding[rank - 2] : 0,
                           rank >= 1 ? p.left_padding[rank - 1] : 0};
  cmsis_nn_dims post_pad = {rank >= 4 ? p.right_padding[rank - 4] : 0,
                            rank >= 3 ? p.right_padding[rank - 3] : 0,
                            rank >= 2 ? p.right_padding[rank - 2] : 0,
                            rank >= 1 ? p.right_padding[rank - 1] : 0};

  arm_pad_s8(input_ptr, output_ptr, pad_value, &input_size, &pre_pad,
             &post_pad);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus PadEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData* data = static_cast<const OpData*>(node->user_data);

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
      PadEvalInt8(context, node);
    } break;
    case kAnetRuntimeInt16: {
      int16_t pad_value =
          constant_values == nullptr
              ? 0
              : *anet_runtime::micro::GetTensorData<int16_t>(constant_values);
      reference_ops::Pad(data->params, anet_runtime::micro::GetTensorShape(input),
                         anet_runtime::micro::GetTensorData<int16_t>(input),
                         &pad_value, anet_runtime::micro::GetTensorShape(output),
                         anet_runtime::micro::GetTensorData<int16_t>(output));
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
  return anet_runtime::micro::RegisterOp(PadInit, PadPrepare, PadEval);
}

// Also register Pad as PadV2.
ANET_MICRO_RUNTIMERegistration Register_PADV2() {
  return anet_runtime::micro::RegisterOp(PadInit, PadPrepare, PadEval);
}

ANET_MICRO_RUNTIMERegistration Register_PAD_INT8() {
  return anet_runtime::micro::RegisterOp(PadInit, PadPrepare, PadEvalInt8);
}

}  // namespace micro
}  // namespace anet_runtime
