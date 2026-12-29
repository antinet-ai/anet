#include "models.h"

anet_cgraph * mtmd_graph_hy_v4::build() {
    const int merge = hparams.n_merge;
    const int pw    = n_patches_x;
    const int ph    = n_patches_y;

    // filled on CPU by mtmd_subcontext::encode(), same as hunyuanvl
    anet_tensor * pos_embd = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_embd, ph * pw);
    anet_set_name(pos_embd, "hunyuanvl_pos_embd");
    anet_set_input(pos_embd);

    anet_tensor * inp = build_inp();
    anet_tensor * cur = build_vit(inp, n_patches, NORM_TYPE_NORMAL, hparams.ffn_op, pos_embd, nullptr);

    cur = build_norm(cur, model.mm_pre_norm_w, nullptr, NORM_TYPE_RMS, eps, -1);

    // [C, W*H] -> [W, H, C] for conv2d
    cur = anet_reshape_3d(ctx0, cur, n_embd, pw, ph);
    cur = anet_permute(ctx0, cur, 2, 0, 1, 3);
    cur = anet_cont(ctx0, cur);

    cur = anet_conv_2d(ctx0, model.mm_0_w, cur, merge, merge, 0, 0, 1, 1);
    cur = anet_add(ctx0, cur, anet_reshape_3d(ctx0, model.mm_0_b, 1, 1, model.mm_0_b->ne[0]));
    cur = anet_gelu_erf(ctx0, cur);
    cur = anet_conv_2d(ctx0, model.mm_1_w, cur, 1, 1, 0, 0, 1, 1);
    cur = anet_add(ctx0, cur, anet_reshape_3d(ctx0, model.mm_1_b, 1, 1, model.mm_1_b->ne[0]));

    const int ow   = pw / merge;
    const int oh   = ph / merge;
    const int idim = (int)cur->ne[2];

    anet_tensor * nl = anet_reshape_4d(ctx0, model.image_newline, 1, 1, idim, 1);
    nl = anet_repeat_4d(ctx0, nl, 1, oh, idim, 1);
    cur = anet_concat(ctx0, cur, nl, 0);

    // [OW+1, OH, OC] -> [OC, (OW+1)*OH]
    cur = anet_permute(ctx0, cur, 1, 2, 0, 3);
    cur = anet_cont_2d(ctx0, cur, idim, (ow + 1) * oh);

    anet_build_forward_expand(gf, cur);
    return gf;
}
