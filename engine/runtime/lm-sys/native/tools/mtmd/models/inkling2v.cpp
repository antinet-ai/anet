#include "models.h"

// ViT with a CLS token, learned position embeddings and 2D RoPE; the patches are merged before the projector
anet_cgraph * mtmd_graph_inkling2v::build() {
    const int n_pos = n_patches + 1;
    auto * pos_w = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos);
    anet_set_name(pos_w, "pos_w");
    anet_set_input(pos_w);
    auto * pos_h = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos);
    anet_set_name(pos_h, "pos_h");
    anet_set_input(pos_h);

    auto * cur = build_inp();
    cb(cur, "patch_embd", -1);
    cur = anet_add(ctx0, cur, resize_position_embeddings(ANET_SCALE_MODE_BILINEAR));
    auto * cls = anet_add(ctx0, model.class_embedding, model.class_position_embedding);
    cur = anet_concat(ctx0, cls, cur, 1);
    cb(cur, "embeddings", -1);

    auto add_pos = [&](anet_tensor * x, const mtmd_layer &) {
        return build_rope_2d(ctx0, x, pos_w, pos_h, hparams.rope_theta, false);
    };
    cur = build_vit(cur, n_pos, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, add_pos);
    cb(cur, "encoder_out", -1);

    // remove CLS token
    cur = anet_view_2d(ctx0, cur, n_embd, n_patches, cur->nb[1], cur->nb[1]);
    cur = build_patch_merge_permute(cur, hparams.n_merge);
    cur = build_ffn(cur, model.mm_1_w, model.mm_1_b, nullptr, nullptr, model.mm_2_w, model.mm_2_b, FFN_GELU_ERF, -1);
    cb(cur, "projected", -1);
    anet_build_forward_expand(gf, cur);
    return gf;
}
