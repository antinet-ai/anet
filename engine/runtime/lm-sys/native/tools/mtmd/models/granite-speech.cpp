#include "models.h"

#include <algorithm>

anet_cgraph * clip_graph_granite_speech::build() {
    const int n_frames     = img.nx();
    const int context_size = hparams.audio_chunk_size;
    const int ctc_layer    = n_layer / 2;
    const int conv_kernel  = hparams.audio_conv_kernel_size;
    const int conv_pad     = conv_kernel / 2;

    const int num_blocks   = (n_frames + context_size - 1) / context_size;
    const int padded_len   = num_blocks * context_size;
    const int remainder    = n_frames % context_size;

    // Calculate projector input dimension based on feature layers
    const int proj_input_dim = n_embd * (hparams.feature_layers.size() + 1);
    const bool use_feature_concat = !hparams.feature_layers.empty();

    anet_tensor * attn_dists = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, context_size * context_size);
    anet_set_name(attn_dists, "attn_dists");
    anet_set_input(attn_dists);

    anet_tensor * attn_mask = nullptr;
    if (remainder > 0) {
        attn_mask = anet_new_tensor_4d(ctx0, ANET_TYPE_F32,
            context_size, context_size, 1, num_blocks);
        anet_set_name(attn_mask, "attn_mask");
        anet_set_input(attn_mask);
    }

    anet_tensor * inp = build_inp_raw(1);
    auto * cur = anet_cont(ctx0, anet_transpose(ctx0, inp));
    cb(cur, "inp_transposed", -1);

    cur = build_mm(model.inp_proj_w, cur);
    cur = anet_add(ctx0, cur, model.inp_proj_b);
    cb(cur, "inp_linear", -1);

    // Capture layer 0 if requested (after input_linear)
    anet_tensor * concat_result = nullptr;
    if (use_feature_concat) {
        if (std::find(hparams.feature_layers.begin(), hparams.feature_layers.end(), 0) != hparams.feature_layers.end()) {
            concat_result = cur;
            cb(concat_result, "feature_layer_0", -1);
        }
    }

    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];
        auto * residual = cur;

        // ffn1 (half-step)
        {
            auto * ffn1 = build_norm(cur, layer.ff_norm_w, layer.ff_norm_b,
                                     NORM_TYPE_NORMAL, eps, il);
            cb(ffn1, "ffn1_norm", il);

            ffn1 = build_ffn(ffn1,
                layer.ff_up_w, layer.ff_up_b,
                nullptr, nullptr,
                layer.ff_down_w, layer.ff_down_b,
                FFN_SILU, il);
            cb(ffn1, "ffn1_out", il);

            residual = anet_add(ctx0, residual, anet_scale(ctx0, ffn1, 0.5f));
            cb(residual, "ffn1_residual", il);
        }

        // build_attn not used here: Shaw RPE needs pos_attn = mul_mat(pos_emb, Q)
        // injected between KQ product and softmax, which build_attn doesn't support
        {
            auto * normed = build_norm(residual, layer.ln_1_w, layer.ln_1_b,
                                       NORM_TYPE_NORMAL, eps, il);
            cb(normed, "attn_norm", il);

            if (n_frames < padded_len) {
                normed = anet_pad(ctx0, normed, 0, padded_len - n_frames, 0, 0);
            }

            anet_tensor * Q = build_mm(layer.q_w, normed);
            anet_tensor * K = build_mm(layer.k_w, normed);
            anet_tensor * V = build_mm(layer.v_w, normed);

            Q = anet_reshape_4d(ctx0, Q, d_head, n_head, context_size, num_blocks);
            K = anet_reshape_4d(ctx0, K, d_head, n_head, context_size, num_blocks);
            V = anet_reshape_4d(ctx0, V, d_head, n_head, context_size, num_blocks);

            anet_tensor * Q_perm = anet_permute(ctx0, Q, 0, 2, 1, 3);
            anet_tensor * K_perm = anet_cont(ctx0, anet_permute(ctx0, K, 0, 2, 1, 3));

            anet_tensor * kq = anet_mul_mat(ctx0, K_perm, Q_perm);

            // Shaw RPE: pos_emb ne[2]=1 broadcasts against Q ne[2]=num_blocks in mul_mat
            anet_tensor * pos_emb = anet_get_rows(ctx0, layer.attn_rel_pos_emb, attn_dists);
            pos_emb = anet_reshape_3d(ctx0, pos_emb, d_head, context_size, context_size);
            pos_emb = anet_reshape_4d(ctx0, pos_emb, d_head, context_size, 1, context_size);

            anet_tensor * Q_shaw = anet_permute(ctx0, Q, 0, 1, 3, 2);
            anet_tensor * pos_attn = anet_mul_mat(ctx0, pos_emb, Q_shaw);
            pos_attn = anet_cont(ctx0, anet_permute(ctx0, pos_attn, 0, 2, 3, 1));

            anet_tensor * scores = anet_add(ctx0, kq, pos_attn);
            anet_tensor * attn_weights = anet_soft_max_ext(ctx0, scores, attn_mask,
                                                            kq_scale, 0.0f);

            anet_tensor * V_perm = anet_cont(ctx0, anet_permute(ctx0, V, 1, 2, 0, 3));
            anet_tensor * attn_out = anet_mul_mat(ctx0, V_perm, attn_weights);

            attn_out = anet_permute(ctx0, attn_out, 0, 2, 1, 3);
            attn_out = anet_cont_2d(ctx0, attn_out, n_embd, padded_len);

            if (n_frames < padded_len) {
                attn_out = anet_view_2d(ctx0, attn_out,
                    n_embd, n_frames, attn_out->nb[1], 0);
            }

            cur = build_mm(layer.o_w, attn_out);
            cur = anet_add(ctx0, cur, layer.o_b);
            cb(cur, "attn_out", il);
        }

        residual = anet_add(ctx0, residual, cur);

        // conv module
        {
            cur = build_norm(residual, layer.norm_conv_w, layer.norm_conv_b,
                             NORM_TYPE_NORMAL, eps, il);
            cb(cur, "conv_norm", il);

            auto * x = build_mm(layer.conv_pw1_w, cur);
            x = anet_add(ctx0, x, layer.conv_pw1_b);
            cb(x, "conv_pw1", il);

            // GLU: anet has no fused op, manual split + sigmoid gate
            {
                int64_t d = x->ne[0] / 2;
                anet_tensor * gate = anet_sigmoid(ctx0,
                    anet_view_2d(ctx0, x, d, x->ne[1], x->nb[1], d * x->nb[0]));
                x = anet_mul(ctx0,
                    anet_view_2d(ctx0, x, d, x->ne[1], x->nb[1], 0), gate);
                x = anet_cont(ctx0, anet_transpose(ctx0, x));
            }
            cb(x, "conv_glu", il);

            x = anet_pad(ctx0, x, conv_pad, 0, 0, 0);
            x = anet_roll(ctx0, x, conv_pad, 0, 0, 0);
            x = anet_pad(ctx0, x, conv_pad, 0, 0, 0);
            x = anet_ssm_conv(ctx0, x, layer.conv_dw_w);
            cb(x, "conv_dw", il);

            // folded batch norm
            x = anet_add(ctx0, anet_mul(ctx0, x, layer.conv_norm_w), layer.conv_norm_b);
            x = anet_silu(ctx0, x);
            cb(x, "conv_bn_silu", il);

            x = build_mm(layer.conv_pw2_w, x);
            x = anet_add(ctx0, x, layer.conv_pw2_b);
            cb(x, "conv_pw2", il);

            cur = x;
        }

        residual = anet_add(ctx0, residual, cur);

        // ffn2 (half-step)
        {
            auto * ffn2 = build_norm(residual, layer.ff_norm_1_w, layer.ff_norm_1_b,
                                     NORM_TYPE_NORMAL, eps, il);
            cb(ffn2, "ffn2_norm", il);

            ffn2 = build_ffn(ffn2,
                layer.ff_up_1_w, layer.ff_up_1_b,
                nullptr, nullptr,
                layer.ff_down_1_w, layer.ff_down_1_b,
                FFN_SILU, il);
            cb(ffn2, "ffn2_out", il);

            residual = anet_add(ctx0, residual, anet_scale(ctx0, ffn2, 0.5f));
        }

        cur = build_norm(residual, layer.ln_2_w, layer.ln_2_b,
                         NORM_TYPE_NORMAL, eps, il);
        cb(cur, "layer_out", il);

        // Capture intermediate layer (il + 1) if requested
        if (use_feature_concat) {
            if (hparams.is_feature_layer(il + 1)) {
                if (concat_result == nullptr) {
                    concat_result = cur;
                } else {
                    concat_result = anet_concat(ctx0, concat_result, cur, 0);
                }
                cb(concat_result, string_format("feature_layer_%d", il + 1).c_str(), il);
            }
        }

        // CTC branch
        if (il + 1 == ctc_layer) {
            auto * mid = build_mm(model.ctc_out_w, cur);
            mid = anet_add(ctx0, mid, model.ctc_out_b);
            mid = anet_soft_max(ctx0, mid);
            mid = build_mm(model.ctc_out_mid_w, mid);
            mid = anet_add(ctx0, mid, model.ctc_out_mid_b);
            cur = anet_add(ctx0, cur, mid);
            cb(cur, "ctc_branch", il);
        }
    }

    // Append final output to concatenated features if using feature concatenation
    if (use_feature_concat && concat_result != nullptr) {
        concat_result = anet_concat(ctx0, concat_result, cur, 0);
        cb(concat_result, "concat_final", -1);
        cur = concat_result;
    }

    cb(cur, "encoder_out", -1);

    // QFormer projector
    {
        const int window_size     = hparams.audio_proj_window_size;
        const int num_queries     = window_size / hparams.audio_proj_downsample_rate;
        const int proj_n_head     = hparams.audio_proj_head_count;
        const int proj_d_head     = n_embd / proj_n_head;
        const float proj_kq_scale = 1.0f / sqrtf((float)proj_d_head);
        const float proj_eps      = 1e-12f;
        const int nblocks_proj    = (n_frames + window_size - 1) / window_size;
        const int padded_proj     = nblocks_proj * window_size;

        if (n_frames < padded_proj) {
            cur = anet_pad(ctx0, cur, 0, padded_proj - n_frames, 0, 0);
        }

        anet_tensor * enc_windows = anet_reshape_3d(ctx0, cur, proj_input_dim, window_size, nblocks_proj);

        anet_tensor * queries = build_norm(model.qf_proj_blocks[0].qf_proj_query,
            model.qf_proj_blocks[0].qf_proj_norm_w, model.qf_proj_blocks[0].qf_proj_norm_b,
            NORM_TYPE_NORMAL, proj_eps, -1);
        {
            anet_tensor * q_3d    = anet_reshape_3d(ctx0, queries, n_embd, num_queries, 1);
            anet_tensor * q_shape = anet_new_tensor_3d(ctx0, ANET_TYPE_F32,
                n_embd, num_queries, nblocks_proj);
            queries = anet_repeat(ctx0, q_3d, q_shape);
        }

        for (int il = 0; il < (int)model.qf_proj_blocks[0].qf_proj_layers.size(); il++) {
            const auto & pl = model.qf_proj_blocks[0].qf_proj_layers[il];

            // self-attention
            {
                anet_tensor * Q = anet_add(ctx0, build_mm(pl.q_w, queries), pl.q_b);
                anet_tensor * K = anet_add(ctx0, build_mm(pl.k_w, queries), pl.k_b);
                anet_tensor * V = anet_add(ctx0, build_mm(pl.v_w, queries), pl.v_b);

                Q = anet_reshape_4d(ctx0, Q, proj_d_head, proj_n_head, num_queries, nblocks_proj);
                K = anet_reshape_4d(ctx0, K, proj_d_head, proj_n_head, num_queries, nblocks_proj);
                V = anet_reshape_4d(ctx0, V, proj_d_head, proj_n_head, num_queries, nblocks_proj);

                anet_tensor * sa_out = build_attn(pl.o_w, pl.o_b,
                    Q, K, V, nullptr, proj_kq_scale, il);
                sa_out = anet_reshape_3d(ctx0, sa_out, n_embd, num_queries, nblocks_proj);

                queries = build_norm(anet_add(ctx0, sa_out, queries),
                    pl.ln_1_w, pl.ln_1_b,
                    NORM_TYPE_NORMAL, proj_eps, il);
            }

            // cross-attention
            {
                anet_tensor * Q = anet_add(ctx0, build_mm(pl.cross_attn_q_w, queries), pl.cross_attn_q_b);
                anet_tensor * K = anet_add(ctx0, build_mm(pl.cross_attn_k_w, enc_windows), pl.cross_attn_k_b);
                anet_tensor * V = anet_add(ctx0, build_mm(pl.cross_attn_v_w, enc_windows), pl.cross_attn_v_b);

                Q = anet_reshape_4d(ctx0, Q, proj_d_head, proj_n_head, num_queries, nblocks_proj);
                K = anet_reshape_4d(ctx0, K, proj_d_head, proj_n_head, window_size, nblocks_proj);
                V = anet_reshape_4d(ctx0, V, proj_d_head, proj_n_head, window_size, nblocks_proj);

                anet_tensor * ca_out = build_attn(pl.cross_attn_o_w, pl.cross_attn_o_b,
                    Q, K, V, nullptr, proj_kq_scale, il);
                ca_out = anet_reshape_3d(ctx0, ca_out, n_embd, num_queries, nblocks_proj);

                queries = build_norm(anet_add(ctx0, ca_out, queries),
                    pl.cross_attn_norm_w, pl.cross_attn_norm_b,
                    NORM_TYPE_NORMAL, proj_eps, il);
            }

            // ffn
            {
                anet_tensor * ffn_out = build_ffn(queries,
                    pl.ff_up_w, pl.ff_up_b,
                    nullptr, nullptr,
                    pl.ff_down_w, pl.ff_down_b,
                    FFN_GELU, il);

                queries = build_norm(anet_add(ctx0, ffn_out, queries),
                    pl.ln_2_w, pl.ln_2_b,
                    NORM_TYPE_NORMAL, proj_eps, il);
            }
        }

        cur = anet_reshape_2d(ctx0, queries, n_embd, num_queries * nblocks_proj);
        cur = anet_add(ctx0, build_mm(model.qf_proj_blocks[0].qf_proj_linear_w, cur), model.qf_proj_blocks[0].qf_proj_linear_b);
        cb(cur, "projector_out", -1);
    }

    anet_build_forward_expand(gf, cur);

    return gf;
}
