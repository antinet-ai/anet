// similar to qwen2vl, except for GQA attention
#include "models.h"

anet_cgraph * clip_graph_exaone4_5::build() {
    ANET_ASSERT(model.patch_bias == nullptr);
    ANET_ASSERT(model.class_embedding == nullptr);

    const int batch_size = 1;
    const bool use_window_attn = hparams.n_wa_pattern > 0;
    const int n_wa_pattern     = hparams.n_wa_pattern;
    const int n_pos            = n_patches;
    const int num_position_ids = n_pos * 4;

    const norm_type norm_t = NORM_TYPE_RMS;

    const int64_t n_kv_head = hparams.n_head_kv > 0 ? hparams.n_head_kv : n_head;
    ANET_ASSERT(n_head % n_kv_head == 0);

    int rope_sections[4] = { d_head / 4, d_head / 4, d_head / 4, d_head / 4 };
    const float rope_freq_base = hparams.rope_theta > 0.0f ? hparams.rope_theta : 10000.0f;

    anet_tensor * inp_raw = build_inp_raw();
    anet_tensor * inp = anet_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);

    ANET_ASSERT(img.nx() % (patch_size * 2) == 0);
    ANET_ASSERT(img.ny() % (patch_size * 2) == 0);

    {
        anet_tensor * inp_1 = anet_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
        inp = anet_add(ctx0, inp, inp_1);
        inp = anet_permute(ctx0, inp, 1, 2, 0, 3);
        inp = anet_cont_4d(
            ctx0, inp,
            n_embd * 2, n_patches_x / 2, n_patches_y, batch_size);
        inp = anet_reshape_4d(
            ctx0, inp,
            n_embd * 2, n_patches_x / 2, 2, batch_size * (n_patches_y / 2));
        inp = anet_permute(ctx0, inp, 0, 2, 1, 3);
        inp = anet_cont_3d(
            ctx0, inp,
            n_embd, n_patches_x * n_patches_y, batch_size);
    }

    anet_tensor * positions = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, num_position_ids);
    anet_set_name(positions, "positions");
    anet_set_input(positions);

    anet_tensor * window_mask    = nullptr;
    anet_tensor * window_idx     = nullptr;
    anet_tensor * inv_window_idx = nullptr;

    if (use_window_attn) {
        window_idx = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos / 4);
        anet_set_name(window_idx, "window_idx");
        anet_set_input(window_idx);

        inv_window_idx = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos / 4);
        anet_set_name(inv_window_idx, "inv_window_idx");
        anet_set_input(inv_window_idx);

        window_mask = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_pos, n_pos);
        anet_set_name(window_mask, "window_mask");
        anet_set_input(window_mask);

        if (flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) {
            window_mask = anet_cast(ctx0, window_mask, ANET_TYPE_F16);
        }
    }

    anet_tensor * inpL = inp;

    if (use_window_attn) {
        ANET_ASSERT(batch_size == 1);
        inpL = anet_reshape_2d(ctx0, inpL, n_embd * 4, n_patches_x * n_patches_y * batch_size / 4);
        inpL = anet_get_rows(ctx0, inpL, inv_window_idx);
        inpL = anet_reshape_3d(ctx0, inpL, n_embd, n_patches_x * n_patches_y, batch_size);
    }

    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];
        const bool full_attn = use_window_attn ? (il + 1) % n_wa_pattern == 0 : true;
        anet_tensor * cur = inpL;

        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, norm_t, eps, il);
        cb(cur, "ln1", il);

        {
            ANET_ASSERT(layer.qkv_w != nullptr);
            cur = build_mm(layer.qkv_w, cur);
            if (layer.qkv_b) {
                cur = anet_add(ctx0, cur, layer.qkv_b);
            }

            const int64_t n_embd_kv = d_head * n_kv_head;
            anet_tensor * Qcur = anet_view_3d(ctx0, cur, d_head, n_head, n_patches,
                anet_row_size(cur->type, d_head),
                cur->nb[1],
                0);
            anet_tensor * Kcur = anet_view_3d(ctx0, cur, d_head, n_kv_head, n_patches,
                anet_row_size(cur->type, d_head),
                cur->nb[1],
                anet_row_size(cur->type, n_embd));
            anet_tensor * Vcur = anet_view_3d(ctx0, cur, d_head, n_kv_head, n_patches,
                anet_row_size(cur->type, d_head),
                cur->nb[1],
                anet_row_size(cur->type, n_embd + n_embd_kv));

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            Qcur = anet_rope_multi(
                ctx0, Qcur, positions, nullptr,
                d_head / 2, rope_sections, ANET_ROPE_TYPE_VISION, 32768, rope_freq_base, 1, 0, 1, 32, 1);
            Kcur = anet_rope_multi(
                ctx0, Kcur, positions, nullptr,
                d_head / 2, rope_sections, ANET_ROPE_TYPE_VISION, 32768, rope_freq_base, 1, 0, 1, 32, 1);

            cb(Qcur, "Qcur_rope", il);
            cb(Kcur, "Kcur_rope", il);
            cb(Vcur, "Vcur", il);

            anet_tensor * attn_mask = full_attn ? nullptr : window_mask;
            cur = build_attn(layer.o_w, layer.o_b, Qcur, Kcur, Vcur, attn_mask, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        cur = anet_add(ctx0, cur, inpL);
        inpL = cur;

        cb(cur, "ffn_inp", il);

        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, norm_t, eps, il);
        cb(cur, "ffn_inp_normed", il);

        cur = build_ffn(cur,
            layer.ff_up_w, layer.ff_up_b,
            layer.ff_gate_w, layer.ff_gate_b,
            layer.ff_down_w, layer.ff_down_b,
            hparams.ffn_op, il);

        cb(cur, "ffn_out", il);

        cur = anet_add(ctx0, inpL, cur);
        cb(cur, "layer_out", il);

        inpL = cur;
    }

    anet_tensor * embeddings = inpL;
    embeddings = build_norm(embeddings, model.post_ln_w, model.post_ln_b, norm_t, eps, n_layer);
    embeddings = anet_reshape_3d(ctx0, embeddings, n_embd * 4, n_pos / 4, batch_size);
    embeddings = build_ffn(embeddings,
        model.mm_0_w, model.mm_0_b,
        nullptr, nullptr,
        model.mm_1_w, model.mm_1_b,
        FFN_GELU,
        -1);

    if (use_window_attn) {
        ANET_ASSERT(batch_size == 1);
        embeddings = anet_reshape_2d(ctx0, embeddings, hparams.projection_dim, n_patches_x * n_patches_y / 4);
        embeddings = anet_get_rows(ctx0, embeddings, window_idx);
        embeddings = anet_reshape_3d(ctx0, embeddings, hparams.projection_dim, n_patches_x * n_patches_y / 4, batch_size);
    }

    anet_build_forward_expand(gf, embeddings);

    return gf;
}
