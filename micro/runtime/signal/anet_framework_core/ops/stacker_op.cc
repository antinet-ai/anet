#include <cstdint>

#include "signal/anet_framework_core/ops/shape_inference_utils.h"
#include "anet_framework/c/ops.h"
#include "anet_framework/c/tf_status.h"

namespace anet_framework {
namespace signal {
namespace {

void StackerShape(TF_ShapeInferenceContext* raw_ctx, TF_Status* status) {
  ShapeInferenceContext ctx(raw_ctx, status);
  int num_channels = 0;
  int stacker_left_context = 0;
  int stacker_right_context = 0;
  if (!ctx.GetAttr("num_channels", &num_channels) ||
      !ctx.GetAttr("stacker_left_context", &stacker_left_context) ||
      !ctx.GetAttr("stacker_right_context", &stacker_right_context)) {
    return;
  }

  int64_t output_frames = stacker_left_context + 1 + stacker_right_context;
  ShapeHandle in = ctx.WithRank(ctx.Input(0), 1);
  ctx.CheckDim(in, 0, num_channels);
  ctx.SetOutput(0, ctx.VectorFromSize(num_channels * output_frames));
  ctx.SetOutput(1, ctx.Scalar());
}

// Registers the SignalStacker custom op (documented in stacker_op.py).
// TODO(b/286250473): change back name after name clash resolved
__attribute__((constructor)) void RegisterSignalStackerOp() {
  SignalOpDefBuilder("SignalStacker")
      .Attr("num_channels: int >= 1")
      .Attr("stacker_left_context: int >= 0")
      .Attr("stacker_right_context: int >= 0")
      .Attr("stacker_step: int >= 1")
      .Input("input: int16")
      .Output("output: int16")
      .Output("output_valid: bool")
      .SetShapeFn(&StackerShape)
      .Register();
}

}  // namespace
}  // namespace signal
}  // namespace anet_framework
