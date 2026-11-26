#include "anet_runtime/micro/kernels/internal/reference/pad.h"

#include <string.h>

#include "anet_runtime/micro/c/common.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/pad.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {


#if ESP_NN
// Espressif fast path: 4D pads that only touch the spatial dims reduce to
// per-row memset/memcpy. Values are identical to the reference element walk.
static bool PadSpatialFast(const anet_runtime::micro::PadParams& p,
                           const anet_runtime::micro::RuntimeShape& in_shape,
                           const int8_t* in, int8_t pad_value,
                           const anet_runtime::micro::RuntimeShape& out_shape, int8_t* out) {
  if (in_shape.DimensionsCount() != 4 || p.left_padding_count != 4 ||
      p.right_padding_count != 4) {
    return false;
  }
  if (p.left_padding[0] != 0 || p.right_padding[0] != 0 ||
      p.left_padding[3] != 0 || p.right_padding[3] != 0) {
    return false;
  }
  const int32_t B = in_shape.Dims(0), H = in_shape.Dims(1),
                W = in_shape.Dims(2), C = in_shape.Dims(3);
  const int32_t OH = out_shape.Dims(1), OW = out_shape.Dims(2);
  const int32_t pt = p.left_padding[1], pl = p.left_padding[2];
  const int32_t pb = p.right_padding[1];
  // Sizes below are unsigned: leave negative paddings to the reference.
  if (pt < 0 || pl < 0 || pb < 0 || p.right_padding[2] < 0) {
    return false;
  }
  const size_t in_row = (size_t)W * C;
  const size_t out_row = (size_t)OW * C;
  for (int32_t b = 0; b < B; b++) {
    int8_t* ob = out + (size_t)b * OH * out_row;
    const int8_t* ib = in + (size_t)b * H * in_row;
    memset(ob, pad_value, (size_t)pt * out_row);
    for (int32_t h = 0; h < H; h++) {
      int8_t* dst = ob + (size_t)(pt + h) * out_row;
      memset(dst, pad_value, (size_t)pl * C);
      memcpy(dst + (size_t)pl * C, ib + (size_t)h * in_row, in_row);
      memset(dst + (size_t)(pl + W) * C, pad_value,
             out_row - (size_t)(pl + W) * C);
    }
    memset(ob + (size_t)(pt + H) * out_row, pad_value, (size_t)pb * out_row);
  }
  return true;
}
#endif  // ESP_NN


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
      int8_t pad_value;
      if (constant_values == nullptr) {
        pad_value = static_cast<uint8_t>(data->output_zero_point);
      } else {
        pad_value = *anet_runtime::micro::GetTensorData<int8_t>(constant_values);
      }
#if ESP_NN
      if (PadSpatialFast(data->params, anet_runtime::micro::GetTensorShape(input),
                         anet_runtime::micro::GetTensorData<int8_t>(input),
                         pad_value, anet_runtime::micro::GetTensorShape(output),
                         anet_runtime::micro::GetTensorData<int8_t>(output))) {
      } else if (data->params.resizing_category == ResizingCategory::kImageStyle) {
#else
      if (data->params.resizing_category == ResizingCategory::kImageStyle) {
#endif  // ESP_NN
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

}  // namespace micro
}  // namespace anet_runtime
