#include "signal/anet_framework_core/ops/shape_inference_utils.h"
#include "anet_framework/c/ops.h"
#include "anet_framework/c/tf_status.h"

namespace anet_framework {
namespace signal {
namespace {

void DelayShape(TF_ShapeInferenceContext* raw_ctx, TF_Status* status) {
  ShapeInferenceContext ctx(raw_ctx, status);
  ShapeHandle out = ctx.WithRankAtLeast(ctx.Input(0), 1);
  ctx.SetOutput(0, out);
}

// Registers the SignalDelay custom op (documented in delay_op.py).
// TODO(b/286250473): change back name after name clash resolved
__attribute__((constructor)) void RegisterSignalDelayOp() {
  SignalOpDefBuilder("SignalDelay")
      .Attr("delay_length: int >= 0")
      .Input("input: int16")
      .Output("output: int16")
      .SetShapeFn(&DelayShape)
      .Register();
}

}  // namespace
}  // namespace signal
}  // namespace anet_framework
