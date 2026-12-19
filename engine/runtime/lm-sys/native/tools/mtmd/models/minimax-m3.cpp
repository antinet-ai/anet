#include "models.h"

anet_tensor * clip_graph_minimax_m3::apply_rope(
        anet_tensor * x, anet_tensor * pos_h, anet_tensor * pos_w) {
    const int64_t Hn  = x->ne[1];
    const int64_t P   = x->ne[2];
    const size_t  es  = anet_element_size(x);
    const int     dh  = (int) x->ne[0];
    const int     axd = 2 * ((2 * (dh / 2) / 3) / 2);

    ANET_ASSERT(x->nb[0] == es);
    ANET_ASSERT(3 * axd <= dh);

    const float th  = hparams.rope_theta;

    // layout of x is [t, h, w, pad]
    // t is unrotated, h and w are rotated, pad is unrotated
    // note: everything from n_dims onward untouched, so w and pad are rotated in one call.
    auto sl = [&](int off, int n) {
        return anet_cont(ctx0, anet_view_3d(ctx0, x, n, Hn, P, x->nb[1], x->nb[2], (size_t) off * es));
    };
    anet_tensor * t = sl(0,       axd);
    anet_tensor * h = sl(axd,     axd);
    anet_tensor * w = sl(2 * axd, dh - 2 * axd); // w + pad

    h = anet_rope_ext(ctx0, h, pos_h, nullptr, axd, ANET_ROPE_TYPE_NEOX, 0, th, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    w = anet_rope_ext(ctx0, w, pos_w, nullptr, axd, ANET_ROPE_TYPE_NEOX, 0, th, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    return anet_concat(ctx0, anet_concat(ctx0, t, h, 0), w, 0);
}

anet_cgraph * clip_graph_minimax_m3::build() {
    ANET_ASSERT(model.patch_bias     == nullptr);
    ANET_ASSERT(model.class_embedding == nullptr);
    ANET_ASSERT(model.patch_embeddings_0 && model.patch_embeddings_1);
    ANET_ASSERT(model.mm_1_w && model.mm_2_w);
    ANET_ASSERT(model.mm_merger_fc1_w && model.mm_merger_fc2_w);

    const int batch_size = 1;
    const int n_pos      = n_patches;
    const int merge      = hparams.n_merge;

    // patch embedding
    anet_tensor * inp_raw = build_inp_raw();
    anet_tensor * inp = anet_add(ctx0,
        anet_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1),
        anet_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1));

    // spatial merge
    {
        inp = anet_permute(ctx0, inp, 1, 2, 0, 3);
        inp = anet_cont_4d(ctx0, inp, n_embd * merge, n_patches_x / merge, n_patches_y, batch_size);
        inp = anet_reshape_4d(ctx0, inp, n_embd * merge, n_patches_x / merge, merge, batch_size * (n_patches_y / merge));
        inp = anet_permute(ctx0, inp, 0, 2, 1, 3);
        inp = anet_cont_3d(ctx0, inp, n_embd, n_patches_x * n_patches_y, batch_size);
    }

    // t (time axis) is always 0 for now, so we leave it unrotated
    anet_tensor * pos_h = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos);
    anet_set_name(pos_h, "minimax_pos_h"); anet_set_input(pos_h);
    anet_tensor * pos_w = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos);
    anet_set_name(pos_w, "minimax_pos_w"); anet_set_input(pos_w);

    anet_tensor * inpL = build_vit(
        inp, n_pos, NORM_TYPE_NORMAL, FFN_GELU_ERF, nullptr,
        [&](anet_tensor * c, const clip_layer &) {
            return apply_rope(c, pos_h, pos_w);
        });

    // projector
    anet_tensor * emb = inpL;
    emb = build_ffn(emb, model.mm_1_w, model.mm_1_b,
                    nullptr, nullptr,
                    model.mm_2_w, model.mm_2_b, FFN_GELU_ERF, -1);

    const int64_t proj = emb->ne[0];
    emb = anet_reshape_2d(ctx0, emb, proj * merge * merge, n_pos / (merge * merge));

    emb = build_ffn(emb, model.mm_merger_fc1_w, model.mm_merger_fc1_b,
                    nullptr, nullptr,
                    model.mm_merger_fc2_w, model.mm_merger_fc2_b, FFN_GELU_ERF, -1);

    anet_build_forward_expand(gf, emb);
    return gf;
}
