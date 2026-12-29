#include "models.h"

anet_cgraph * mtmd_graph_yue2_gen::build() {
    const auto & y = model.yue2;

    if (gen_process == MTMD_SUBCTX_GEN_PROCESS_LATENT_IN || gen_process == MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT) {
        const bool is_in = gen_process == MTMD_SUBCTX_GEN_PROCESS_LATENT_IN;
        anet_tensor * w = is_in ? y.inp_w : y.out_w;
        anet_tensor * b = is_in ? y.inp_b : y.out_b;
        anet_tensor * cur = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, w->ne[0], n_rows);
        anet_set_name(cur, "inp_feats");
        anet_set_input(cur);
        cur = anet_add(ctx0, build_mm(w, cur), b);
        anet_set_name(cur, "out_feats");
        anet_set_output(cur);
        anet_build_forward_expand(gf, cur);
        return gf;
    }

    ANET_ASSERT(gen_process == MTMD_SUBCTX_GEN_PROCESS_GEN_WAV);

    anet_tensor * inp = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_latent, n_rows);
    anet_set_name(inp, "inp_feats");
    anet_set_input(inp);

    anet_tensor * x = anet_cont(ctx0, anet_transpose(ctx0, inp)); // [T, n_latent]
    x = build_snake_vae(x, model.snake_vae); // [T, n_channels]

    x = anet_cont(ctx0, anet_transpose(ctx0, x)); // interleaved
    anet_set_name(x, "out_audio");
    anet_set_output(x);
    anet_build_forward_expand(gf, x);
    return gf;
}
