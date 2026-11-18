#include "signal/anet_framework_core/ops/shape_inference_utils.h"
#include "anet_framework/c/ops.h"
#include "anet_framework/c/tf_status.h"

namespace anet_framework {
namespace signal {
namespace {

void PcanShape(TF_ShapeInferenceContext* raw_ctx, TF_Status* status) {
  ShapeInferenceContext ctx(raw_ctx, status);
  ctx.WithRank(ctx.Input(0), 1);
  ShapeHandle out = ctx.WithRank(ctx.Input(1), 1);
  ctx.WithRank(ctx.Input(2), 1);
  ctx.SetOutput(0, out);
}

// Registers the SignalPCAN custom op (documented in pcan_op.py).
__attribute__((constructor)) void RegisterSignalPcanOp() {
  SignalOpDefBuilder("SignalPCAN")
      .Attr("snr_shift: int")
      .Input("input: uint32")
      .Input("noise_estimate: uint32")
      .Input("gain_lut: int16")
      .Output("output: uint32")
      .SetShapeFn(&PcanShape)
      .Register();
}

}  // namespace
}  // namespace signal
}  // namespace anet_framework
