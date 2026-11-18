#include <cstdint>

#include "signal/anet_framework_core/ops/shape_inference_utils.h"
#include "anet_framework/c/ops.h"
#include "anet_framework/c/tf_status.h"

namespace anet_framework {
namespace signal {
namespace {

void FramerShape(TF_ShapeInferenceContext* raw_ctx, TF_Status* status) {
  ShapeInferenceContext ctx(raw_ctx, status);
  int frame_step = 0;
  int frame_size = 0;
  if (!ctx.GetAttr("frame_step", &frame_step) ||
      !ctx.GetAttr("frame_size", &frame_size)) {
    return;
  }

  ShapeHandle in = ctx.WithRankAtLeast(ctx.Input(0), 1);
  DimensionHandle last_dim = ctx.Dim(in, -1);
  ShapeHandle frame_size_vec = ctx.VectorFromSize(frame_size);
  ShapeHandle out;
  if (ctx.ValueKnown(last_dim)) {
    int64_t n_frames = ctx.Value(last_dim) / frame_step;
    out = ctx.Concatenate(ctx.ReplaceLastDim(in, n_frames), frame_size_vec);
  } else {
    out = ctx.Concatenate(in, frame_size_vec);
  }
  ctx.SetOutput(0, out);
  ctx.SetOutput(1, ctx.Scalar());
}

// Registers the SignalFramer custom op (documented in framer_op.py).
// TODO(b/286250473): change back name after name clash resolved
__attribute__((constructor)) void RegisterSignalFramerOp() {
  SignalOpDefBuilder("SignalFramer")
      .Attr("frame_size: int >= 1")
      .Attr("frame_step: int >= 1")
      .Attr("prefill: bool")
      .Input("input: int16")
      .Output("output: int16")
      .Output("output_valid: bool")
      .SetShapeFn(&FramerShape)
      .Register();
}

}  // namespace
}  // namespace signal
}  // namespace anet_framework
