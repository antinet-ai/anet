#include "models.h"

anet_tensor * mtmd_graph_nemotron_omni::build_inp_with_temporal_merge() {
    if (n_batch == 1 && !img_batch->is_video) {
        return build_inp();
    }

    ANET_ASSERT(n_batch == 1 || n_batch == 2);
    ANET_ASSERT(model.patch_embeddings_1 != nullptr);
    ANET_ASSERT(model.patch_embeddings_1->ne[2] == 6);

    anet_tensor * inp_raw = build_inp_raw();
    if (n_batch == 1) {
        // pad the last video frame inside the graph
        inp_raw = anet_concat(ctx0, inp_raw, inp_raw, 2);
    } else {
        inp_raw = anet_reshape_4d(ctx0, inp_raw, img.nx(), img.ny(), 6, 1);
    }

    anet_tensor * inp = anet_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    inp = anet_reshape_3d(ctx0, inp, n_patches, n_embd, 1);
    return anet_cont(ctx0, anet_transpose(ctx0, inp));
}

anet_cgraph * mtmd_graph_nemotron_omni::build() {
    ANET_ASSERT(model.class_embedding != nullptr);
    ANET_ASSERT(model.position_embeddings != nullptr);

    const int n_registers = model.class_embedding->ne[1];
    const int n_pos = n_patches + n_registers;

    anet_tensor * inp = build_inp_with_temporal_merge();

    inp = anet_add(ctx0, inp, resize_position_embeddings(ANET_SCALE_MODE_BILINEAR));
    cb(inp, "inp_pos", -1);

    inp = anet_concat(ctx0, model.class_embedding, inp, 1);

    anet_tensor * cur = build_vit(inp, n_pos, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, nullptr);

    cur = anet_view_2d(ctx0, cur,
        n_embd, n_patches,
        anet_row_size(cur->type, n_embd),
        n_registers * anet_row_size(cur->type, n_embd));

    cur = build_patch_merge_permute(cur, model.hparams.n_merge);

    {
        cur = build_norm(cur, model.mm_0_w, nullptr, NORM_TYPE_RMS, 1e-5, -1);
        cur = build_ffn(cur, model.mm_1_w, nullptr, nullptr, nullptr, model.mm_3_w, nullptr, FFN_RELU_SQR, -1);
    }

    anet_build_forward_expand(gf, cur);

    return gf;
}
