#include "models.h"

anet_cgraph * mtmd_graph_sensenova_u1::build() {
    ANET_ASSERT(model.patch_embeddings_0 != nullptr);
    ANET_ASSERT(model.patch_bias != nullptr);
    ANET_ASSERT(model.mm_0_w != nullptr);
    ANET_ASSERT(model.mm_0_b != nullptr);
    ANET_ASSERT(hparams.n_merge == 2);

    anet_tensor * pos_x = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_patches);
    anet_set_name(pos_x, "pos_x");
    anet_set_input(pos_x);

    anet_tensor * pos_y = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_patches);
    anet_set_name(pos_y, "pos_y");
    anet_set_input(pos_y);

    anet_tensor * inp = build_inp();
    inp = anet_gelu(ctx0, inp);

    // Apply adjacent-pair 2D RoPE to patch embeddings before downsampling.
    inp = anet_reshape_4d(ctx0, inp, n_embd, 1, n_patches, n_batch);
    inp = build_rope_2d(ctx0, inp, pos_x, pos_y, hparams.rope_theta, false);
    inp = anet_reshape_3d(ctx0, inp, n_embd, n_patches, n_batch);
    cb(inp, "patch_embd_rope", -1);

    inp = anet_reshape_4d(ctx0, inp, n_embd, n_patches_x, n_patches_y, n_batch);
    inp = anet_cont(ctx0, anet_permute(ctx0, inp, 2, 0, 1, 3));
    inp = anet_conv_2d(ctx0, model.mm_0_w, inp,
            hparams.n_merge, hparams.n_merge, 0, 0, 1, 1);

    const int n_output_patches = n_patches / (hparams.n_merge * hparams.n_merge);
    inp = anet_cont(ctx0, anet_permute(ctx0, inp, 1, 2, 0, 3));
    inp = anet_reshape_3d(ctx0, inp, n_mmproj_embd, n_output_patches, n_batch);
    inp = anet_add(ctx0, inp, model.mm_0_b);
    cb(inp, "proj_out", -1);

    anet_build_forward_expand(gf, inp);
    return gf;
}
