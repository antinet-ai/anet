#include "models.h"
#include <cmath>

anet_cgraph * mtmd_graph_gemma4ua::build() {
    anet_tensor * inp = build_inp_raw(1);

    auto cur = anet_cont(ctx0, anet_permute(ctx0, inp, 1, 0, 2, 3));

    // Gemma4UnifiedMultimodalEmbedder
    {
        // embedding_pre_projection_norm
        cur = anet_rms_norm(ctx0, cur, hparams.eps);
        cur = build_mm(model.mm_input_proj_w, cur);
        cb(cur, "projected", -1);
    }

    anet_build_forward_expand(gf, cur);
    return gf;
}
