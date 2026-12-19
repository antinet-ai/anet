#include "models.h"

anet_tensor * clip_graph_qwen2vl::build_inp_with_temporal_merge() {
    anet_tensor * inp_raw = build_inp_raw();

    ANET_ASSERT(img.nx() % (patch_size * 2) == 0);
    ANET_ASSERT(img.ny() % (patch_size * 2) == 0);

    const size_t nb1 = anet_row_size(inp_raw->type, img.nx());
    const size_t nb2 = anet_row_size(inp_raw->type, img.nx() * img.ny());

    if (n_batch == 1) {
        // still image input
        return anet_add(ctx0,
            anet_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1),
            anet_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1));
    } else if (n_batch == 2) {
        // 2 frames input (video input)
        anet_tensor * inp_0 = anet_view_3d(ctx0, inp_raw,
                                    img.nx(), img.ny(), 3, nb1, nb2, 0);
        anet_tensor * inp_1 = anet_view_3d(ctx0, inp_raw,
                                    img.nx(), img.ny(), 3, nb1, nb2,
                                    nb2 * 3); // move to the second frame
        return anet_add(ctx0,
            anet_conv_2d(ctx0, model.patch_embeddings_0, inp_0, patch_size, patch_size, 0, 0, 1, 1),
            anet_conv_2d(ctx0, model.patch_embeddings_1, inp_1, patch_size, patch_size, 0, 0, 1, 1));
    } else {
        ANET_ASSERT(false && "n_batch > 2 is not supported");
    }
}

anet_cgraph * clip_graph_qwen2vl::build() {
    ANET_ASSERT(model.patch_bias == nullptr);
    ANET_ASSERT(model.class_embedding == nullptr);

    const int batch_size       = 1;
    const bool use_window_attn = hparams.n_wa_pattern > 0;
    const int n_wa_pattern     = hparams.n_wa_pattern;
    const int n_pos            = n_patches;
    const int num_position_ids = n_pos * 4; // m-rope requires 4 dim per position

    norm_type norm_t = proj_type == PROJECTOR_TYPE_QWEN25VL
        ? NORM_TYPE_RMS // qwen 2.5 vl
        : NORM_TYPE_NORMAL; // qwen 2 vl

    int mrope_sections[4] = {d_head/4, d_head/4, d_head/4, d_head/4};

    anet_tensor * inp = build_inp_with_temporal_merge();

    // second conv dimension
    {
        inp = anet_permute(ctx0, inp, 1, 2, 0, 3);  // [w, h, c, b] -> [c, w, h, b]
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

    anet_tensor * inpL           = inp;
    anet_tensor * window_mask    = nullptr;
    anet_tensor * window_idx     = nullptr;
    anet_tensor * inv_window_idx = nullptr;

    anet_tensor * positions = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, num_position_ids);
    anet_set_name(positions, "positions");
    anet_set_input(positions);

    // pre-layernorm
    if (model.pre_ln_w) {
        inpL = build_norm(inpL, model.pre_ln_w, model.pre_ln_b, norm_t, eps, -1);
    }

    if (use_window_attn) {
        // handle window attention inputs
        inv_window_idx = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos / 4);
        anet_set_name(inv_window_idx, "inv_window_idx");
        anet_set_input(inv_window_idx);
        // mask for window attention
        window_mask = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_pos, n_pos);
        anet_set_name(window_mask, "window_mask");
        anet_set_input(window_mask);

        // if flash attn is used, we need to pad the mask and cast to f16
        if (flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) {
            window_mask = anet_cast(ctx0, window_mask, ANET_TYPE_F16);
        }

        // inpL shape: [n_embd, n_patches_x * n_patches_y, batch_size]
        ANET_ASSERT(batch_size == 1);
        inpL = anet_reshape_2d(ctx0, inpL, n_embd * 4, n_patches_x * n_patches_y * batch_size / 4);
        inpL = anet_get_rows(ctx0, inpL, inv_window_idx);
        inpL = anet_reshape_3d(ctx0, inpL, n_embd, n_patches_x * n_patches_y, batch_size);
    }

    // loop over layers
    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];
        const bool full_attn = use_window_attn ? (il + 1) % n_wa_pattern == 0 : true;

        anet_tensor * cur = inpL; // inpL = residual, cur = hidden_states

        // layernorm1
        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, norm_t, eps, il);
        cb(cur, "ln1", il);

        // self-attention
        {
            anet_tensor * Qcur = anet_add(ctx0,
                build_mm(layer.q_w, cur), layer.q_b);
            anet_tensor * Kcur = anet_add(ctx0,
                build_mm(layer.k_w, cur), layer.k_b);
            anet_tensor * Vcur = anet_add(ctx0,
                build_mm(layer.v_w, cur), layer.v_b);

            Qcur = anet_reshape_3d(ctx0, Qcur, d_head, n_head, n_patches);
            Kcur = anet_reshape_3d(ctx0, Kcur, d_head, n_head, n_patches);
            Vcur = anet_reshape_3d(ctx0, Vcur, d_head, n_head, n_patches);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            // apply M-RoPE
            Qcur = anet_rope_multi(
                ctx0, Qcur, positions, nullptr,
                d_head/2, mrope_sections, ANET_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
            Kcur = anet_rope_multi(
                ctx0, Kcur, positions, nullptr,
                d_head/2, mrope_sections, ANET_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);

            cb(Qcur, "Qcur_rope", il);
            cb(Kcur, "Kcur_rope", il);

            anet_tensor * attn_mask = full_attn ? nullptr : window_mask;

            cur = build_attn(layer.o_w, layer.o_b,
                Qcur, Kcur, Vcur, attn_mask, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        // re-add the layer input, e.g., residual
        cur = anet_add(ctx0, cur, inpL);

        inpL = cur; // inpL = residual, cur = hidden_states

        cb(cur, "ffn_inp", il);

        // layernorm2
        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, norm_t, eps, il);
        cb(cur, "ffn_inp_normed", il);

        // ffn
        cur = build_ffn(cur,
            layer.ff_up_w, layer.ff_up_b,
            layer.ff_gate_w, layer.ff_gate_b,
            layer.ff_down_w, layer.ff_down_b,
            hparams.ffn_op, il);

        cb(cur, "ffn_out", il);

        // residual 2
        cur = anet_add(ctx0, inpL, cur);
        cb(cur, "layer_out", il);

        inpL = cur;
    }

    // post-layernorm
    if (model.post_ln_w) {
        inpL = build_norm(inpL, model.post_ln_w, model.post_ln_b, norm_t, eps, n_layer);
    }

    // multimodal projection
    anet_tensor * embeddings = inpL;
    embeddings = anet_reshape_3d(ctx0, embeddings, n_embd * 4, n_pos / 4, batch_size);
    embeddings = build_ffn(embeddings,
                        model.mm_0_w, model.mm_0_b,
                        nullptr, nullptr,
                        model.mm_1_w, model.mm_1_b,
                        FFN_GELU,
                        -1);

    if (use_window_attn) {
        window_idx = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos / 4);
        anet_set_name(window_idx, "window_idx");
        anet_set_input(window_idx);

        // embeddings shape: [n_embd, n_patches_x * n_patches_y, batch_size]
        ANET_ASSERT(batch_size == 1);
        embeddings = anet_reshape_2d(ctx0, embeddings, hparams.projection_dim, n_patches_x * n_patches_y / 4);
        embeddings = anet_get_rows(ctx0, embeddings, window_idx);
        embeddings = anet_reshape_3d(ctx0, embeddings, hparams.projection_dim, n_patches_x * n_patches_y / 4, batch_size);
    }

    // build the graph
    anet_build_forward_expand(gf, embeddings);

    return gf;
}
