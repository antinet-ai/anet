#include "models.h"

anet_cgraph * clip_graph_minicpmv::build() {
    ANET_ASSERT(model.class_embedding == nullptr);
    const int n_pos       = n_patches;
    const int n_embd_proj = n_mmproj_embd;

    // position embeddings for the projector (not for ViT)
    // see: https://huggingface.co/openbmb/MiniCPM-o-2_6/blob/main/resampler.py#L70
    // base frequency omega
    anet_tensor * omega = anet_new_tensor_1d(ctx0, ANET_TYPE_F32, n_embd_proj / 4);
    anet_set_name(omega, "omega");
    anet_set_input(omega);

    // 2D input positions (using float for sinusoidal embeddings)
    anet_tensor * pos_h = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, 1, n_pos);
    anet_set_name(pos_h, "pos_h");
    anet_set_input(pos_h);
    anet_tensor * pos_w = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, 1, n_pos);
    anet_set_name(pos_w, "pos_w");
    anet_set_input(pos_w);

    // for selecting learned pos embd, used by ViT
    struct anet_tensor * positions = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos);
    anet_set_name(positions, "positions");
    anet_set_input(positions);

    anet_tensor * learned_pos_embd = anet_get_rows(ctx0, model.position_embeddings, positions);

    anet_tensor * inp = build_inp();
    anet_tensor * embeddings = build_vit(
                            inp, n_pos,
                            NORM_TYPE_NORMAL,
                            hparams.ffn_op,
                            learned_pos_embd,
                            nullptr);

    // resampler projector (it is just another transformer)

    anet_tensor * q = model.mm_model_query;
    anet_tensor * v = build_mm(model.mm_model_kv_proj, embeddings);

    // norm
    q = build_norm(q, model.mm_model_ln_q_w,  model.mm_model_ln_q_b,  NORM_TYPE_NORMAL, eps, -1);
    v = build_norm(v, model.mm_model_ln_kv_w, model.mm_model_ln_kv_b, NORM_TYPE_NORMAL, eps, -1);

    // calculate sinusoidal pos embd
    anet_tensor * pos_embed = nullptr;
    {
        // outer product
        anet_tensor * omega_b = anet_repeat_4d(ctx0, omega, omega->ne[0], n_pos, 1, 1); // n_pos rows
        anet_tensor * theta_x = anet_mul(ctx0, omega_b, pos_w);
        anet_tensor * theta_y = anet_mul(ctx0, omega_b, pos_h);
        // sin and cos
        anet_tensor * pos_embd_x = anet_concat(
            ctx0,
            anet_sin(ctx0, theta_x),
            anet_cos(ctx0, theta_x),
            0 // concat on first dim
        );
        anet_tensor * pos_embd_y = anet_concat(
            ctx0,
            anet_sin(ctx0, theta_y),
            anet_cos(ctx0, theta_y),
            0 // concat on first dim
        );
        pos_embed = anet_concat(ctx0, pos_embd_x, pos_embd_y, 0);
    }

    // k = v + pos_embed
    anet_tensor * k = anet_add(ctx0, v, pos_embed);

    // attention
    {
        const int d_head = 128;
        int n_head = n_embd_proj/d_head;
        // Use actual config value if available, otherwise fall back to hardcoded values
        int num_query = hparams.minicpmv_query_num;
        anet_tensor * Q = anet_add(ctx0,
            build_mm(model.mm_model_attn_q_w, q),
            model.mm_model_attn_q_b);
        anet_tensor * K = anet_add(ctx0,
            build_mm(model.mm_model_attn_k_w, k),
            model.mm_model_attn_k_b);
        anet_tensor * V = anet_add(ctx0,
            build_mm(model.mm_model_attn_v_w, v),
            model.mm_model_attn_v_b);

        Q = anet_reshape_3d(ctx0, Q, d_head, n_head, num_query);
        K = anet_reshape_3d(ctx0, K, d_head, n_head, n_pos);
        V = anet_reshape_3d(ctx0, V, d_head, n_head, n_pos);

        cb(Q, "resampler_Q", -1);
        cb(K, "resampler_K", -1);
        cb(V, "resampler_V", -1);

        float resampler_kq_scale = 1.0f/ sqrtf(float(d_head));
        embeddings = build_attn(
            model.mm_model_attn_o_w,
            model.mm_model_attn_o_b,
            Q, K, V, nullptr, resampler_kq_scale, -1);
        cb(embeddings, "resampler_attn_out", -1);
    }
    // layernorm
    embeddings = build_norm(embeddings, model.mm_model_ln_post_w, model.mm_model_ln_post_b, NORM_TYPE_NORMAL, eps, -1);

    // projection
    embeddings = build_mm(model.mm_model_proj, embeddings);

    // build the graph
    anet_build_forward_expand(gf, embeddings);

    return gf;
}

anet_cgraph * clip_graph_minicpmv4_6::build() {
    const int insert_lid = hparams.insert_layer_id;
    const int n_pos      = n_patches;
    const int half_h     = n_patches_y / 2;
    const int half_w     = n_patches_x / 2;
    const int n_ds       = half_h * half_w;     // after ViT merger 2x2 downsample
    const int qh         = half_h / 2;
    const int qw         = half_w / 2;
    const int n_ds2      = qh * qw;             // after final merger 2x2 downsample

    auto add_i32_input = [&](const char * name, int n) {
        anet_tensor * t = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n);
        anet_set_name(t, name);
        anet_set_input(t);
        return t;
    };

    // position indices for ViT learned positional embeddings
    anet_tensor * positions = add_i32_input("positions", n_pos);
    anet_tensor * learned_pos_embd = anet_get_rows(ctx0, model.position_embeddings, positions);

    // ViT merger window reorder indices + block-diagonal mask
    // (mask layout follows qwen2vl: -inf except for 4x4 blocks on the diagonal,
    // so each window-major group of 4 tokens only attends to itself)
    anet_tensor * vit_merger_window_idx     = add_i32_input("vit_merger_window_idx", n_pos);
    anet_tensor * vit_merger_inv_window_idx = add_i32_input("vit_merger_inv_window_idx", n_pos);
    anet_tensor * vit_merger_window_mask    = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_pos, n_pos);
    anet_set_name(vit_merger_window_mask, "vit_merger_window_mask");
    anet_set_input(vit_merger_window_mask);
    if (flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) {
        vit_merger_window_mask = anet_cast(ctx0, vit_merger_window_mask, ANET_TYPE_F16);
    }

    // ViT merger 2x2 downsample gather indices
    anet_tensor * vit_merger_ds_idx_0 = add_i32_input("vit_merger_ds_idx_0", n_ds);
    anet_tensor * vit_merger_ds_idx_1 = add_i32_input("vit_merger_ds_idx_1", n_ds);
    anet_tensor * vit_merger_ds_idx_2 = add_i32_input("vit_merger_ds_idx_2", n_ds);
    anet_tensor * vit_merger_ds_idx_3 = add_i32_input("vit_merger_ds_idx_3", n_ds);

    // final merger 2x2 downsample gather indices
    anet_tensor * merger_ds_idx_0 = add_i32_input("merger_ds_idx_0", n_ds2);
    anet_tensor * merger_ds_idx_1 = add_i32_input("merger_ds_idx_1", n_ds2);
    anet_tensor * merger_ds_idx_2 = add_i32_input("merger_ds_idx_2", n_ds2);
    anet_tensor * merger_ds_idx_3 = add_i32_input("merger_ds_idx_3", n_ds2);

    // patch embedding + positional embedding
    anet_tensor * inp = build_inp();
    inp = anet_add(ctx0, inp, learned_pos_embd);
    cb(inp, "pos_embed", -1);

    anet_tensor * inpL = inp;
    if (model.pre_ln_w) {
        inpL = build_norm(inpL, model.pre_ln_w, model.pre_ln_b, NORM_TYPE_NORMAL, eps, -1);
        cb(inpL, "pre_ln", -1);
    }

    // ViT layers 0..insert_layer_id (inclusive)
    // Mirrors the separate-qkv path of clip_graph::build_vit so the two manually
    // unrolled segments around the ViT merger read like build_vit() expansions.
    for (int il = 0; il <= insert_lid; il++) {
        auto & layer = model.layers[il];
        anet_tensor * cur = inpL;

        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, eps, il);
        cb(cur, "layer_inp_normed", il);

        {
            anet_tensor * Qcur = build_mm(layer.q_w, cur);
            if (layer.q_b) {
                Qcur = anet_add(ctx0, Qcur, layer.q_b);
            }
            anet_tensor * Kcur = build_mm(layer.k_w, cur);
            if (layer.k_b) {
                Kcur = anet_add(ctx0, Kcur, layer.k_b);
            }
            anet_tensor * Vcur = build_mm(layer.v_w, cur);
            if (layer.v_b) {
                Vcur = anet_add(ctx0, Vcur, layer.v_b);
            }

            Qcur = anet_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
            Kcur = anet_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos);
            Vcur = anet_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos);
            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(layer.o_w, layer.o_b, Qcur, Kcur, Vcur, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        if (layer.ls_1_w) {
            cur = anet_mul(ctx0, cur, layer.ls_1_w);
            cb(cur, "attn_out_scaled", il);
        }
        cur = anet_add(ctx0, cur, inpL);
        inpL = cur;
        cb(cur, "ffn_inp", il);

        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, eps, il);
        cb(cur, "ffn_inp_normed", il);

        cur = build_ffn(cur, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, layer.ff_gate_b,
                        layer.ff_down_w, layer.ff_down_b, hparams.ffn_op, il);
        cb(cur, "ffn_out", il);

        if (layer.ls_2_w) {
            cur = anet_mul(ctx0, cur, layer.ls_2_w);
            cb(cur, "ffn_out_scaled", il);
        }
        cur = anet_add(ctx0, inpL, cur);
        cb(cur, "layer_out", il);

        inpL = cur;
    }

    // ViT merger: window self-attention
    // Tokens are reordered to window-major (4 tokens per window are contiguous),
    // and a block-diagonal mask restricts attention to within each window. This
    // mirrors the qwen2vl windowed-attention pattern so build_attn() can pick the
    // flash-attention path when available.
    {
        anet_tensor * residual = inpL;
        anet_tensor * cur = build_norm(inpL,
            model.vit_merger_ln1_w, model.vit_merger_ln1_b,
            NORM_TYPE_NORMAL, eps, -1);
        cb(cur, "vit_merger_attn_inp_normed", -1);

        cur = anet_get_rows(ctx0, cur, vit_merger_window_idx);
        cb(cur, "vit_merger_window_reorder", -1);

        anet_tensor * Qcur = build_mm(model.vit_merger_attn_q_w, cur);
        if (model.vit_merger_attn_q_b) {
            Qcur = anet_add(ctx0, Qcur, model.vit_merger_attn_q_b);
        }
        anet_tensor * Kcur = build_mm(model.vit_merger_attn_k_w, cur);
        if (model.vit_merger_attn_k_b) {
            Kcur = anet_add(ctx0, Kcur, model.vit_merger_attn_k_b);
        }
        anet_tensor * Vcur = build_mm(model.vit_merger_attn_v_w, cur);
        if (model.vit_merger_attn_v_b) {
            Vcur = anet_add(ctx0, Vcur, model.vit_merger_attn_v_b);
        }

        Qcur = anet_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
        Kcur = anet_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos);
        Vcur = anet_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos);
        cb(Qcur, "vit_merger_Qcur", -1);
        cb(Kcur, "vit_merger_Kcur", -1);
        cb(Vcur, "vit_merger_Vcur", -1);

        cur = build_attn(model.vit_merger_attn_o_w, model.vit_merger_attn_o_b,
                         Qcur, Kcur, Vcur, vit_merger_window_mask, kq_scale, -1);
        cb(cur, "vit_merger_attn_out", -1);

        cur = anet_get_rows(ctx0, cur, vit_merger_inv_window_idx);
        inpL = anet_add(ctx0, cur, residual);
        cb(inpL, "vit_merger_attn_residual", -1);
    }

    // ViT merger: 2x2 spatial downsample + MLP (4 tokens -> 1)
    {
        anet_tensor * p0 = anet_get_rows(ctx0, inpL, vit_merger_ds_idx_0);
        anet_tensor * p1 = anet_get_rows(ctx0, inpL, vit_merger_ds_idx_1);
        anet_tensor * p2 = anet_get_rows(ctx0, inpL, vit_merger_ds_idx_2);
        anet_tensor * p3 = anet_get_rows(ctx0, inpL, vit_merger_ds_idx_3);

        anet_tensor * mean_res = anet_add(ctx0, p0, p1);
        mean_res = anet_add(ctx0, mean_res, p2);
        mean_res = anet_add(ctx0, mean_res, p3);
        mean_res = anet_scale(ctx0, mean_res, 0.25f);
        cb(mean_res, "vit_merger_ds_mean_res", -1);

        anet_tensor * cat = anet_concat(ctx0, p0, p1, 0);
        cat = anet_concat(ctx0, cat, p2, 0);
        cat = anet_concat(ctx0, cat, p3, 0);

        anet_tensor * cur = build_norm(cat,
            model.vit_merger_ds_ln_w, model.vit_merger_ds_ln_b,
            NORM_TYPE_NORMAL, eps, -1);
        cb(cur, "vit_merger_ds_normed", -1);

        // ViTWindowAttentionMerger downsample MLP uses gelu_pytorch_tanh (FFN_GELU)
        cur = build_ffn(cur,
            model.vit_merger_ds_up_w,   model.vit_merger_ds_up_b,
            nullptr, nullptr,
            model.vit_merger_ds_down_w, model.vit_merger_ds_down_b,
            FFN_GELU, -1);
        cb(cur, "vit_merger_ds_mlp_out", -1);

        inpL = anet_add(ctx0, cur, mean_res);
        cb(inpL, "vit_merger_ds_out", -1);
    }

    // ViT layers (insert_layer_id+1)..n_layer-1, operating on the downsampled tokens
    {
        const int64_t n_pos_ds = n_ds;
        for (int il = insert_lid + 1; il < n_layer; il++) {
            auto & layer = model.layers[il];
            anet_tensor * cur = inpL;

            cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, eps, il);
            cb(cur, "layer_inp_normed", il);

            {
                anet_tensor * Qcur = build_mm(layer.q_w, cur);
                if (layer.q_b) {
                    Qcur = anet_add(ctx0, Qcur, layer.q_b);
                }
                anet_tensor * Kcur = build_mm(layer.k_w, cur);
                if (layer.k_b) {
                    Kcur = anet_add(ctx0, Kcur, layer.k_b);
                }
                anet_tensor * Vcur = build_mm(layer.v_w, cur);
                if (layer.v_b) {
                    Vcur = anet_add(ctx0, Vcur, layer.v_b);
                }

                Qcur = anet_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos_ds);
                Kcur = anet_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos_ds);
                Vcur = anet_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos_ds);
                cb(Qcur, "Qcur", il);
                cb(Kcur, "Kcur", il);
                cb(Vcur, "Vcur", il);

                cur = build_attn(layer.o_w, layer.o_b, Qcur, Kcur, Vcur, nullptr, kq_scale, il);
                cb(cur, "attn_out", il);
            }

            if (layer.ls_1_w) {
                cur = anet_mul(ctx0, cur, layer.ls_1_w);
                cb(cur, "attn_out_scaled", il);
            }
            cur = anet_add(ctx0, cur, inpL);
            inpL = cur;
            cb(cur, "ffn_inp", il);

            cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, eps, il);
            cb(cur, "ffn_inp_normed", il);

            cur = build_ffn(cur, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, layer.ff_gate_b,
                            layer.ff_down_w, layer.ff_down_b, hparams.ffn_op, il);
            cb(cur, "ffn_out", il);

            if (layer.ls_2_w) {
                cur = anet_mul(ctx0, cur, layer.ls_2_w);
                cb(cur, "ffn_out_scaled", il);
            }
            cur = anet_add(ctx0, inpL, cur);
            cb(cur, "layer_out", il);

            inpL = cur;
        }
    }

    if (model.post_ln_w) {
        inpL = build_norm(inpL, model.post_ln_w, model.post_ln_b, NORM_TYPE_NORMAL, eps, -1);
        cb(inpL, "post_ln", -1);
    }

    // Final Merger (DownsampleMLP): another 2x2 spatial merge -> projector embedding
    {
        anet_tensor * p0 = anet_get_rows(ctx0, inpL, merger_ds_idx_0);
        anet_tensor * p1 = anet_get_rows(ctx0, inpL, merger_ds_idx_1);
        anet_tensor * p2 = anet_get_rows(ctx0, inpL, merger_ds_idx_2);
        anet_tensor * p3 = anet_get_rows(ctx0, inpL, merger_ds_idx_3);

        anet_tensor * cat = anet_concat(ctx0, p0, p1, 0);
        cat = anet_concat(ctx0, cat, p2, 0);
        cat = anet_concat(ctx0, cat, p3, 0);

        anet_tensor * cur = build_norm(cat,
            model.mm_input_norm_w, model.mm_input_norm_b,
            NORM_TYPE_NORMAL, eps, -1);
        cb(cur, "merger_normed", -1);

        // MiniCPMV4_6DownsampleMLP uses nn.GELU() (erf-based, FFN_GELU_ERF)
        cur = build_ffn(cur,
            model.mm_ffn_up_w,   model.mm_ffn_up_b,
            nullptr, nullptr,
            model.mm_ffn_down_w, model.mm_ffn_down_b,
            FFN_GELU_ERF, -1);
        cb(cur, "merger_out", -1);

        inpL = cur;
    }

    anet_build_forward_expand(gf, inpL);
    return gf;
}
