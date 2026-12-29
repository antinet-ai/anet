#include "models.h"

anet_tensor * mtmd_graph_pixtral::build_mm(anet_tensor * w, anet_tensor * x) const {
    anet_tensor * cur = anet_mul_mat(ctx0, w, x);
    anet_prec_set_acc(cur, ANET_PREC_BF16);
    return cur;
}

anet_cgraph * mtmd_graph_pixtral::build() {
    const int n_merge = hparams.n_merge;

    // 2D input positions
    anet_tensor * pos_h = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_patches);
    anet_set_name(pos_h, "pos_h");
    anet_set_input(pos_h);

    anet_tensor * pos_w = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_patches);
    anet_set_name(pos_w, "pos_w");
    anet_set_input(pos_w);

    auto add_pos = [&](anet_tensor * cur, const mtmd_layer &) {
        return build_rope_2d(ctx0, cur, pos_h, pos_w, hparams.rope_theta, true);
    };

    anet_tensor * inp = build_inp();
    anet_tensor * cur = build_vit(
                            inp, n_patches,
                            NORM_TYPE_RMS,
                            hparams.ffn_op,
                            nullptr, // no learned pos embd
                            add_pos);

    // mistral small 3.1 patch merger
    if (model.mm_patch_merger_w) {
        ANET_ASSERT(hparams.n_merge > 0);

        cur = anet_mul(ctx0, anet_rms_norm(ctx0, cur, eps), model.mm_input_norm_w);

        // reshape image tokens to 2D grid
        cur = anet_reshape_3d(ctx0, cur, n_embd, n_patches_x, n_patches_y);
        cur = anet_permute(ctx0, cur, 2, 0, 1, 3); // [x, y, n_embd]
        cur = anet_cont(ctx0, cur);

        // torch.nn.functional.unfold is just an im2col under the hood
        // we just need a dummy kernel to make it work
        const size_t esz = anet_element_size(cur);
        anet_tensor * kernel = anet_view_3d(ctx0, cur, n_merge, n_merge, cur->ne[2],
                                            n_merge*esz, n_merge*n_merge*esz, 0);
        cur = anet_im2col(ctx0, kernel, cur, n_merge, n_merge, 0, 0, 1, 1, true, inp->type);

        // project to n_embd
        cur = anet_reshape_2d(ctx0, cur, cur->ne[0], cur->ne[1] * cur->ne[2]);
        cur = build_mm(model.mm_patch_merger_w, cur);
    }

    // LlavaMultiModalProjector (always using GELU activation)
    {
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU,
            -1);
    }

    // arrangement of the [IMG_BREAK] token
    if (model.token_embd_img_break) {
        // not efficient, but works
        // the trick is to view the embeddings as a 3D tensor with shape [n_embd, n_patches_per_row, n_rows]
        // and then concatenate the [IMG_BREAK] token to the end of each row, aka n_patches_per_row dimension
        // after the concatenation, we have a tensor with shape [n_embd, n_patches_per_row + 1, n_rows]

        const int p_y             = n_patches_y / n_merge;
        const int p_x             = n_patches_x / n_merge;
        const int p_total         = p_x * p_y;
        const int n_embd_text     = cur->ne[0];
        const int n_tokens_output = p_total + p_y - 1; // one [IMG_BREAK] per row, except the last row

        anet_tensor * tmp = anet_reshape_3d(ctx0, cur, n_embd_text, p_x, p_y);
        anet_tensor * tok = anet_repeat_4d(ctx0, model.token_embd_img_break, n_embd_text, 1, p_y, 1);
        tmp = anet_concat(ctx0, tmp, tok, 1);
        cur = anet_view_2d(ctx0, tmp,
            n_embd_text, n_tokens_output,
            anet_row_size(tmp->type, n_embd_text), 0);
    }

    // build the graph
    anet_build_forward_expand(gf, cur);

    return gf;
}
