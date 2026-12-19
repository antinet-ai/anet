#include <cstdint>

#include "signal/anet_framework_core/ops/shape_inference_utils.h"
#include "anet_framework/c/ops.h"
#include "anet_framework/c/tf_status.h"

namespace anet_framework {
namespace signal {
namespace {

void WindowShape(TF_ShapeInferenceContext* raw_ctx, TF_Status* status) {
  ShapeInferenceContext ctx(raw_ctx, status);
  ShapeHandle weights = ctx.WithRank(ctx.Input(1), 1);
  ShapeHandle out = ctx.WithRankAtLeast(ctx.Input(0), 1);
  DimensionHandle dim_in = ctx.Dim(out, -1);
  if (ctx.ValueKnown(ctx.Dim(weights, 0))) {
    int64_t expected = ctx.ValueKnown(dim_in) ? ctx.Value(dim_in) : -1;
    ctx.CheckDim(weights, 0, expected);
  }
  ctx.SetOutput(0, out);
}

// Registers the SignalWindow custom op (documented in window_op.py).
// TODO(b/286250473): change back name to "Window" after name clash resolved
__attribute__((constructor)) void RegisterSignalWindowOp() {
  SignalOpDefBuilder("SignalWindow")
      .Attr("shift: int")
      .Input("input: int16")
      .Input("weights: int16")
      .Output("output: int16")
      .SetShapeFn(&WindowShape)
      .Register();
}

}  // namespace
}  // namespace signal
}  // namespace anet_framework
