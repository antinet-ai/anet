#include "signal/anet_framework_core/ops/shape_inference_utils.h"
#include "anet_framework/c/ops.h"
#include "anet_framework/c/tf_status.h"

namespace anet_framework {
namespace signal {
namespace {

void EnergyShape(TF_ShapeInferenceContext* raw_ctx, TF_Status* status) {
  ShapeInferenceContext ctx(raw_ctx, status);
  ShapeHandle in = ctx.WithRank(ctx.Input(0), 1);
  DimensionHandle dim0 = ctx.Dim(in, 0);
  if (ctx.ValueKnown(dim0)) {
    ctx.SetOutput(0, ctx.VectorFromSize(ctx.Value(dim0) / 2));
  } else {
    ctx.SetOutput(0, in);
  }
}

// Registers the SignalEnergy custom op (documented in energy_op.py).
// TODO(b/286250473): change back name after name clash resolved
__attribute__((constructor)) void RegisterSignalEnergyOp() {
  SignalOpDefBuilder("SignalEnergy")
      .Attr("start_index: int")
      .Attr("end_index: int")
      .Input("input: int16")
      .Output("output: uint32")
      .SetShapeFn(&EnergyShape)
      .Register();
}

}  // namespace
}  // namespace signal
}  // namespace anet_framework
