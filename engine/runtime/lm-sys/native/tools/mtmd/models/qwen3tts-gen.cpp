#include "models.h"

#include <string>

// on-device sampling: top-k, top-p, then a random draw
anet_tensor * mtmd_graph_qwen3tts_gen::code_gen::do_sampling(anet_tensor * logits, anet_tensor * inp_rand) const {
    logits = anet_reshape_1d(ctx0, logits, anet_nelements(logits));
    const int64_t n_vocab = logits->ne[0];

    // sort a's rows by idx
    auto sort_by = [this](anet_tensor * a, anet_tensor * idx) {
        anet_tensor * a2d = anet_reshape_2d(ctx0, a, 1, a->ne[0]);
        return anet_reshape_1d(ctx0, anet_get_rows(ctx0, a2d, idx), idx->ne[0]);
    };

    anet_tensor * cur        = logits;
    anet_tensor * candidates = nullptr; // maps row index back to vocab id

    if (top_k > 0 && top_k < n_vocab) {
        anet_tensor * idx = anet_top_k(ctx0, cur, top_k);
        candidates = idx;
        cur        = sort_by(cur, idx);
        cb(cur, "sample_top_k_logits", -1);
    }

    if (top_p < 1.0f) {
        anet_tensor * sorted_idx    = anet_argsort(ctx0, cur, ANET_SORT_ORDER_DESC);
        anet_tensor * sorted_logits = sort_by(cur, sorted_idx);
        candidates = candidates ? sort_by(candidates, sorted_idx) : sorted_idx;

        anet_tensor * probs = anet_soft_max(ctx0, sorted_logits);
        anet_tensor * cdf   = anet_cumsum(ctx0, probs);

        // keep_mask[i] = 1 once cdf[i] crosses top_p
        anet_tensor * cdf_scaled = anet_scale_bias(ctx0, cdf, -1.0f, top_p);
        anet_tensor * keep_mask  = anet_step(ctx0, cdf_scaled);
        anet_tensor * idxf       = anet_sum(ctx0, keep_mask);
        idxf = anet_clamp(ctx0, idxf, 0.0f, (float) keep_mask->ne[0] - 1);
        anet_tensor * ones = anet_scale_bias(ctx0, idxf, 0.0f, 1.0f);

        // top-p must include the crossing element, so force it to 1
        anet_tensor * keep_mask_2d = anet_reshape_2d(ctx0, keep_mask, 1, keep_mask->ne[0]);
        keep_mask_2d = anet_set_rows(ctx0, keep_mask_2d, ones, anet_cast(ctx0, idxf, ANET_TYPE_I32));
        keep_mask    = anet_reshape_1d(ctx0, keep_mask_2d, keep_mask->ne[0]);

        // log(1) = 0 (keep), log(0) = -inf (drop)
        anet_tensor * bias = anet_log(ctx0, keep_mask);
        cur = anet_add(ctx0, sorted_logits, bias);
        cb(cur, "sample_top_p_logits", -1);
    }

    // draw one token: find where the cdf crosses inp_rand
    anet_tensor * probs  = anet_soft_max(ctx0, cur);
    anet_tensor * cumsum = anet_cumsum(ctx0, probs);

    anet_tensor * diff       = anet_sub(ctx0, cumsum, inp_rand);
    anet_tensor * cross_mask = anet_step(ctx0, diff);
    anet_tensor * idxf       = anet_sum(ctx0, cross_mask);
    anet_tensor * idx        = anet_cast(ctx0, anet_scale_bias(ctx0, idxf, -1.0f, (float) cross_mask->ne[0]), ANET_TYPE_I32);

    if (candidates) {
        anet_tensor * cand_2d = anet_reshape_2d(ctx0, candidates, 1, candidates->ne[0]);
        idx = anet_get_rows(ctx0, cand_2d, idx);
    }
    cb(idx, "sample_token_id", -1);

    return idx;
}

// returns a new cache with row row_idx set to value
anet_tensor * mtmd_graph_qwen3tts_gen::code_gen::cache_set(anet_tensor * cache, int row_idx, anet_tensor * value) const {
    const int64_t n_embd  = cache->ne[0];
    const int64_t n_cache = cache->ne[1];
    ANET_ASSERT(row_idx >= 0 && row_idx < n_cache);

    // append value as the last row, then gather it back into place
    anet_tensor * value_2d  = anet_reshape_2d(ctx0, value, n_embd, 1);
    anet_tensor * cache_ext = anet_concat(ctx0, cache, value_2d, 1); // [n_embd, n_cache + 1]

    // gather indices [0..row_idx-1, n_cache, row_idx+1..n_cache-1]
    // built via concat, since anet_set_rows needs F32/F16 values, not an I32 index array
    anet_tensor * idx = const_i32(cache, (float) n_cache);
    if (row_idx > 0) {
        anet_tensor * prefix = anet_cast(ctx0, anet_arange(ctx0, 0.0f, (float) row_idx, 1.0f), ANET_TYPE_I32);
        idx = anet_concat(ctx0, prefix, idx, 0);
    }
    if (row_idx < n_cache - 1) {
        anet_tensor * suffix = anet_cast(ctx0, anet_arange(ctx0, (float) (row_idx + 1), (float) n_cache, 1.0f), ANET_TYPE_I32);
        idx = anet_concat(ctx0, idx, suffix, 0);
    }

    anet_tensor * result = anet_get_rows(ctx0, cache_ext, idx);
    cb(result, "cache_set_out", -1);
    return result;
}

// builds a const i32 with no host upload: view a tensor, zero it via scale, add value, cast to i32
anet_tensor * mtmd_graph_qwen3tts_gen::code_gen::const_i32(anet_tensor * anchor, float value) const {
    anet_tensor * v = anet_view_1d(ctx0, anchor, 1, 0);
    if (v->type != ANET_TYPE_F32) {
        v = anet_cast(ctx0, v, ANET_TYPE_F32);
    }
    return anet_cast(ctx0, anet_scale_bias(ctx0, v, 0.0f, value), ANET_TYPE_I32);
}

// causal keep-mask row for a query at position pos, window size n_kv_pad
anet_tensor * mtmd_graph_qwen3tts_gen::code_gen::causal_mask_row(int64_t n_kv_pad, int pos) const {
    anet_tensor * ones = anet_fill(ctx0, anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_kv_pad, n_kv_pad), 1.0f);
    anet_tensor * keep = anet_tri(ctx0, ones, ANET_TRI_TYPE_LOWER_DIAG);
    anet_tensor * row  = anet_view_1d(ctx0, keep, n_kv_pad, (size_t) pos * keep->nb[1]);
    anet_tensor * mask = anet_log(ctx0, row); // 0 = keep, -inf = masked
    mask = anet_reshape_4d(ctx0, mask, n_kv_pad, 1, 1, 1);
    if (flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED) {
        mask = anet_cast(ctx0, mask, ANET_TYPE_F16);
    }
    return mask;
}

// talker hidden size -> predictor hidden size (small_to_mtp_projection)
anet_tensor * mtmd_graph_qwen3tts_gen::code_gen::project_in(anet_tensor * cur) const {
    if (!model.gen_code_proj_in_w) {
        return cur;
    }
    cur = anet_mul_mat(ctx0, model.gen_code_proj_in_w, cur);
    if (model.gen_code_proj_in_b) {
        cur = anet_add(ctx0, cur, model.gen_code_proj_in_b);
    }
    return cur;
}

// one transformer layer at position pos; writes k/v into k_cache_layer/v_cache_layer at row pos
anet_tensor * mtmd_graph_qwen3tts_gen::code_gen::layer_forward(
        anet_tensor * cur,
        const mtmd_layer & layer,
        anet_tensor * inp_pos,
        anet_tensor * kq_mask,
        anet_tensor *& k_cache_layer,
        anet_tensor *& v_cache_layer,
        int64_t n_kv_pad,
        int pos,
        int il) const {
    const int     n_head    = hparams.n_head;
    const int     n_head_kv = hparams.n_head_kv;
    const int64_t d_head    = layer.q_w->ne[1] / n_head; // real head_dim, not n_embd / n_head
    const float   kq_scale  = 1.0f / sqrtf((float) d_head);

    anet_tensor * residual = cur;

    anet_tensor * h = anet_rms_norm(ctx0, cur, hparams.eps);
    h = anet_mul(ctx0, h, layer.ln_1_w);

    anet_tensor * q = anet_mul_mat(ctx0, layer.q_w, h);
    anet_tensor * k = anet_mul_mat(ctx0, layer.k_w, h);
    anet_tensor * v = anet_mul_mat(ctx0, layer.v_w, h);

    q = anet_reshape_3d(ctx0, q, d_head, n_head, 1);
    k = anet_reshape_3d(ctx0, k, d_head, n_head_kv, 1);

    // fish_s2 fast AR has no qk norm
    if (layer.q_norm) {
        q = anet_rms_norm(ctx0, q, hparams.eps);
        q = anet_mul(ctx0, q, layer.q_norm);
        k = anet_rms_norm(ctx0, k, hparams.eps);
        k = anet_mul(ctx0, k, layer.k_norm);
    }

    q = anet_rope_ext(ctx0, q, inp_pos, nullptr, (int) d_head, ANET_ROPE_TYPE_NEOX, 0,
                      hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = anet_rope_ext(ctx0, k, inp_pos, nullptr, (int) d_head, ANET_ROPE_TYPE_NEOX, 0,
                      hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    // write k/v into the cache at row pos, flat layout
    anet_tensor * k_flat = anet_reshape_1d(ctx0, k, d_head * n_head_kv);
    k_cache_layer = cache_set(k_cache_layer, pos, k_flat);
    v_cache_layer = cache_set(v_cache_layer, pos, v);

    anet_tensor * q_cur = anet_reshape_4d(ctx0, q, d_head, n_head, 1, 1);
    anet_tensor * k_cur = anet_reshape_4d(ctx0, k_cache_layer, d_head, n_head_kv, n_kv_pad, 1);
    anet_tensor * v_cur = anet_reshape_4d(ctx0, v_cache_layer, d_head, n_head_kv, n_kv_pad, 1);

    anet_tensor * attn_out = build_attn(layer.o_w, layer.o_b, q_cur, k_cur, v_cur, kq_mask, kq_scale, il);

    cur = anet_add(ctx0, residual, attn_out);

    anet_tensor * h2 = anet_rms_norm(ctx0, cur, hparams.eps);
    h2 = anet_mul(ctx0, h2, layer.ln_2_w);

    anet_tensor * gate = anet_mul_mat(ctx0, layer.ff_gate_w, h2);
    anet_tensor * up   = anet_mul_mat(ctx0, layer.ff_up_w, h2);
    anet_tensor * gu   = anet_swiglu_split(ctx0, gate, up);
    anet_tensor * down = anet_mul_mat(ctx0, layer.ff_down_w, gu);

    return anet_add(ctx0, cur, down);
}

// position 0: hidden bridge, seeds the k/v cache, no sampling
// position 1: embed(code0), sample with lm_head[0], write out_code_cache[1]
void mtmd_graph_qwen3tts_gen::code_gen::prefill(
        std::vector<anet_tensor *> & k_cache,
        std::vector<anet_tensor *> & v_cache,
        anet_tensor *& out_code_cache,
        anet_tensor * h_state,
        anet_tensor * code0_embd,
        anet_tensor * inp_rand) const {
    const int64_t n_kv_pad = k_cache[0]->ne[1];

    {
        anet_tensor * cur     = project_in(h_state);
        anet_tensor * kq_mask = causal_mask_row(n_kv_pad, 0);
        anet_tensor * inp_pos = const_i32(k_cache[0], 0.0f);
        for (size_t il = 0; il < model.layers.size(); il++) {
            cur = layer_forward(cur, model.layers[il], inp_pos, kq_mask, k_cache[il], v_cache[il], n_kv_pad, 0, (int) il);
        }
        // position 0's output is unused, it only seeded the cache
    }

    {
        anet_tensor * cur     = project_in(code0_embd);
        anet_tensor * kq_mask = causal_mask_row(n_kv_pad, 1);
        anet_tensor * inp_pos = const_i32(k_cache[0], 1.0f);
        for (size_t il = 0; il < model.layers.size(); il++) {
            cur = layer_forward(cur, model.layers[il], inp_pos, kq_mask, k_cache[il], v_cache[il], n_kv_pad, 1, (int) il);
        }

        cur = anet_rms_norm(ctx0, cur, hparams.eps);
        cur = anet_mul(ctx0, cur, model.gen_code_norm_w);

        anet_tensor * head_w = model.gen_code_head_w;
        anet_tensor * head_g = anet_view_2d(ctx0, head_w, head_w->ne[0], head_w->ne[1], head_w->nb[1], 0); // lm_head[0]
        anet_tensor * logits = anet_mul_mat(ctx0, head_g, cur);

        anet_tensor * sampled = do_sampling(logits, inp_rand);
        out_code_cache = cache_set(out_code_cache, 1, sampled);
    }
}

// one decode step of code_predictor
// at step_idx g:
// - read code from out_code_cache[g], then embed it with codebook table g-1
// - write new kv at cache row g+1, sample with lm_head[g]
// - write result to out_code_cache[g+1]
// step_idx must be in [1, n_acoustic - 1]
anet_tensor * mtmd_graph_qwen3tts_gen::code_gen::step(
        std::vector<anet_tensor *> & k_cache,
        std::vector<anet_tensor *> & v_cache,
        anet_tensor * out_code_cache,
        anet_tensor * inp_rand,
        int step_idx) const {
    const int64_t n_acoustic = model.gen_code_head_w->ne[2];
    ANET_ASSERT(step_idx >= 1 && step_idx < n_acoustic);
    ANET_ASSERT(k_cache.size() == model.layers.size());
    ANET_ASSERT(v_cache.size() == model.layers.size());

    const int64_t n_kv_pad = k_cache[0]->ne[1];
    const int     pos      = step_idx + 1; // new cache row and RoPE position

    // embed the previous code via this step's codebook table (rows are already scalars)
    anet_tensor * code_in = anet_view_1d(ctx0, out_code_cache, 1, (size_t) step_idx * out_code_cache->nb[1]);

    anet_tensor * embd_w = model.gen_code_embd_w; // [n_embd_talker, vocab, n_acoustic]
    anet_tensor * embd_g = anet_view_2d(ctx0, embd_w, embd_w->ne[0], embd_w->ne[1], embd_w->nb[1],
                                        (size_t) (step_idx - 1) * embd_w->nb[2]);
    anet_tensor * cur = anet_get_rows(ctx0, embd_g, code_in);
    cur = anet_reshape_1d(ctx0, cur, cur->ne[0]);
    cb(cur, "step_embd_in", step_idx);

    cur = project_in(cur);
    cb(cur, "step_proj_in", step_idx);

    anet_tensor * kq_mask = causal_mask_row(n_kv_pad, pos);
    anet_tensor * inp_pos = const_i32(k_cache[0], (float) pos);

    for (size_t il = 0; il < model.layers.size(); il++) {
        cur = layer_forward(cur, model.layers[il], inp_pos, kq_mask, k_cache[il], v_cache[il], n_kv_pad, pos, (int) il);
        cb(cur, "step_layer_out", (int) il);
    }

    // final norm, this step's lm_head, sample, write the result
    cur = anet_rms_norm(ctx0, cur, hparams.eps);
    cur = anet_mul(ctx0, cur, model.gen_code_norm_w);

    anet_tensor * head_w = model.gen_code_head_w; // [n_embd_pred, vocab, n_acoustic]
    anet_tensor * head_g = anet_view_2d(ctx0, head_w, head_w->ne[0], head_w->ne[1], head_w->nb[1],
                                        (size_t) step_idx * head_w->nb[2]);
    anet_tensor * logits = anet_mul_mat(ctx0, head_g, cur);
    cb(logits, "step_logits", step_idx);

    anet_tensor * sampled = do_sampling(logits, inp_rand);
    cb(sampled, "step_sampled", step_idx);

    return cache_set(out_code_cache, pos, sampled);
}

// causal conv1d, stride 1: prepend persisted left-context instead of zero-padding, then a plain conv
// x: [T, IC] (T-first). w: [K, IC, OC]. state_name empty means K == 1 (no left-context). returns [T, OC]
anet_tensor * mtmd_graph_qwen3tts_gen::code2wav::causal_conv1d(anet_tensor * x, anet_tensor * w, anet_tensor * b, int dilation, const std::string & state_name) const {
    const int K   = (int) w->ne[0];
    const int pad = (K - 1) * dilation;

    anet_tensor * x_full = x;
    if (pad > 0) {
        anet_tensor * left = state_in.at(state_name); // [pad, IC]
        x_full = anet_concat(ctx0, left, x, 0);
    }
    anet_tensor * y = anet_conv_1d(ctx0, w, x_full, 1, 0, dilation); // [T, OC, 1]
    y = anet_reshape_2d(ctx0, y, y->ne[0], y->ne[1]);
    if (b) {
        y = anet_add(ctx0, y, anet_reshape_2d(ctx0, b, 1, b->ne[0]));
    }
    if (pad > 0) {
        anet_tensor * new_left = anet_cont(ctx0, anet_view_2d(ctx0, x_full, pad, x_full->ne[1], x_full->nb[1],
                                                              (size_t) (x_full->ne[0] - pad) * x_full->nb[0]));
        state_out.push_back({state_name, new_left});
    }
    return y;
}

// causal depthwise conv1d, stride 1, kernel from w's shape.
// x: [T, C]. w: [K, 1, C]. returns [T, C]. see causal_conv1d for the state contract.
anet_tensor * mtmd_graph_qwen3tts_gen::code2wav::causal_conv1d_dw(anet_tensor * x, anet_tensor * w, anet_tensor * b, const std::string & state_name, int dilation) const {
    const int K   = (int) w->ne[0];
    const int pad = (K - 1) * dilation;

    anet_tensor * x_full = x;
    if (pad > 0) {
        anet_tensor * left = state_in.at(state_name); // [pad, C]
        x_full = anet_concat(ctx0, left, x, 0);
    }
    anet_tensor * y = anet_conv_1d_dw(ctx0, w, x_full, 1, 0, dilation); // [T, C, 1]
    y = anet_reshape_2d(ctx0, y, y->ne[0], y->ne[1]);
    if (b) {
        y = anet_add(ctx0, y, anet_reshape_2d(ctx0, b, 1, b->ne[0]));
    }
    if (pad > 0) {
        anet_tensor * new_left = anet_cont(ctx0, anet_view_2d(ctx0, x_full, pad, x_full->ne[1], x_full->nb[1],
                                                              (size_t) (x_full->ne[0] - pad) * x_full->nb[0]));
        state_out.push_back({state_name, new_left});
    }
    return y;
}

// causal ConvTranspose1d, the (kernel - stride) overlap tail is kept as state for the next call
// x: [T, IC], w: [K, OC, IC]. state_name empty means K == stride (no overlap). returns [T * stride, OC]
anet_tensor * mtmd_graph_qwen3tts_gen::code2wav::causal_conv_transpose1d(anet_tensor * x, anet_tensor * w, anet_tensor * b, int stride, const std::string & state_name) const {
    const int     K        = (int) w->ne[0];
    const int     OC       = (int) w->ne[1];
    const int     trim     = K - stride;
    const int64_t emit_len = x->ne[0] * stride;

    // transposed conv as GEMM + col2im scatter-add, y: [emit_len + trim, OC]
    anet_tensor * w2  = anet_reshape_2d(ctx0, w, (int64_t) K * OC, w->ne[2]);
    w2                = anet_cont(ctx0, anet_transpose(ctx0, w2));
    anet_tensor * xt  = anet_cont(ctx0, anet_transpose(ctx0, x));
    anet_tensor * col = anet_mul_mat(ctx0, w2, xt);
    anet_tensor * y   = anet_col2im_1d(ctx0, col, stride, OC, 0);

    anet_tensor * out = y;
    if (trim > 0) {
        anet_tensor * tail = state_in.at(state_name); // [trim, OC]
        anet_tensor * head = anet_add(ctx0, anet_view_2d(ctx0, y, trim, y->ne[1], y->nb[1], 0), tail);
        if (emit_len > trim) {
            anet_tensor * middle = anet_view_2d(ctx0, y, emit_len - trim, y->ne[1], y->nb[1], (size_t) trim * y->nb[0]);
            out = anet_concat(ctx0, head, middle, 0);
        } else {
            out = head;
        }
        anet_tensor * new_tail = anet_cont(ctx0, anet_view_2d(ctx0, y, trim, y->ne[1], y->nb[1], (size_t) emit_len * y->nb[0]));
        state_out.push_back({state_name, new_tail});
    }
    if (b) {
        out = anet_add(ctx0, out, anet_reshape_2d(ctx0, b, 1, b->ne[0]));
    }
    return out;
}

// SnakeBeta activation: y = x + sin(alpha*x)^2 * inv_beta (alpha/inv_beta folded via exp/reciprocal at conversion time)
// x: [T, C]. alpha/beta: [C], broadcasts over T
anet_tensor * mtmd_graph_qwen3tts_gen::code2wav::snake(anet_tensor * x, anet_tensor * alpha, anet_tensor * beta) const {
    anet_tensor * a = anet_reshape_2d(ctx0, alpha, 1, alpha->ne[0]);
    anet_tensor * b = anet_reshape_2d(ctx0, beta,  1, beta->ne[0]);

    // expand reshapes first so mul/sin/sqr/mul/add lands as consecutive nodes, letting backends fuse them
    anet_build_forward_expand(gf, a);
    anet_build_forward_expand(gf, b);

    anet_tensor * s = anet_sin(ctx0, anet_mul(ctx0, x, a));
    s = anet_sqr(ctx0, s);
    s = anet_mul(ctx0, s, b);
    return anet_add(ctx0, x, s);
}

// RVQ codebook decode: T frames of 16 codes -> 512-dim hidden (C-first, [512, T])
// codebook 0 (semantic) and 1..15 (acoustic) sum within their group, project separately, then add
anet_tensor * mtmd_graph_qwen3tts_gen::code2wav::quant_decode(anet_tensor * inp_codes) const {
    const auto & c2w = model.c2w;
    const int64_t T = inp_codes->ne[0];

    // ids for codebook group g over all T frames, [T] I32
    auto group_ids = [&](int g) {
        return anet_view_1d(ctx0, inp_codes, T, (size_t) g * inp_codes->nb[1]);
    };

    anet_tensor * sem     = anet_get_rows(ctx0, c2w.quant_first_cb_w, group_ids(0)); // [256, T]
    anet_tensor * sem_out = anet_mul_mat(ctx0, c2w.quant_first_out_w, sem);          // [512, T]

    anet_tensor * acc = nullptr;
    const int64_t n_acoustic = c2w.quant_rest_cb_w->ne[2];
    for (int g = 1; g <= n_acoustic; g++) {
        anet_tensor * cb_g  = anet_view_2d(ctx0, c2w.quant_rest_cb_w, c2w.quant_rest_cb_w->ne[0], c2w.quant_rest_cb_w->ne[1],
                                           c2w.quant_rest_cb_w->nb[1], (size_t) (g - 1) * c2w.quant_rest_cb_w->nb[2]);
        anet_tensor * embd = anet_get_rows(ctx0, cb_g, group_ids(g)); // [256, T]
        acc = acc ? anet_add(ctx0, acc, embd) : embd;
    }
    anet_tensor * ac_out = anet_mul_mat(ctx0, c2w.quant_rest_out_w, acc); // [512, T]

    anet_tensor * hidden = anet_add(ctx0, sem_out, ac_out);
    cb(hidden, "wav_quant_hidden", -1);
    return hidden;
}

// one pre_transformer layer over a batch of N = sliding_window new frames
// attention runs over [(W-1)-frame prefix from the last batch] + [N new frames]
// RoPE positions come from a persisted counter, so phases line up across batches
anet_tensor * mtmd_graph_qwen3tts_gen::code2wav::tfm_layer_forward(anet_tensor * cur, const mtmd_layer & layer, int il, int64_t window) const {
    const int     n_head    = hparams.wav_tfm_n_head;
    const int     n_head_kv = hparams.wav_tfm_n_head_kv;
    const int64_t d_head    = layer.q_w->ne[1] / n_head;
    const float   kq_scale  = 1.0f / sqrtf((float) d_head);
    const int64_t W         = window > 0 ? window : hparams.wav_tfm_swa; // code2wav: == N, frames per batch
    const int64_t N         = cur->ne[1];
    const int64_t prefix    = W - 1;
    const int64_t total_kv  = prefix + N;

    anet_tensor * residual = cur;
    anet_tensor * h = anet_rms_norm(ctx0, cur, hparams.wav_tfm_eps);
    h = anet_mul(ctx0, h, layer.ln_1_w);

    anet_tensor * q = anet_mul_mat(ctx0, layer.q_w, h); // [n_head*d_head, N]
    anet_tensor * k = anet_mul_mat(ctx0, layer.k_w, h); // [n_head_kv*d_head, N]
    anet_tensor * v = anet_mul_mat(ctx0, layer.v_w, h); // [n_head_kv*d_head, N]

    q = anet_reshape_3d(ctx0, q, d_head, n_head, N);
    k = anet_reshape_3d(ctx0, k, d_head, n_head_kv, N);

    // real, ever-increasing positions: base (persisted) .. base+N-1
    anet_tensor * base   = anet_reshape_1d(ctx0, state_in.at("tfm_pos"), 1);
    anet_tensor * offset = anet_arange(ctx0, 0.0f, (float) N, 1.0f);
    anet_tensor * pos    = anet_cast(ctx0, anet_add(ctx0, offset, base), ANET_TYPE_I32);

    q = anet_rope_ext(ctx0, q, pos, nullptr, (int) d_head, ANET_ROPE_TYPE_NEOX, 0,
                      hparams.wav_tfm_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = anet_rope_ext(ctx0, k, pos, nullptr, (int) d_head, ANET_ROPE_TYPE_NEOX, 0,
                      hparams.wav_tfm_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    // the position counter is the same for all layers, push it once from layer 0
    if (il == 0) {
        state_out.push_back({"tfm_pos", anet_scale_bias(ctx0, state_in.at("tfm_pos"), 1.0f, (float) N)});
    }

    anet_tensor * k_new = anet_reshape_2d(ctx0, k, d_head * n_head_kv, N);
    anet_tensor * v_new = anet_reshape_2d(ctx0, v, d_head * n_head_kv, N);

    anet_tensor * old_k = state_in.at("tfm_k_" + std::to_string(il)); // [d_head*n_head_kv, W-1]
    anet_tensor * old_v = state_in.at("tfm_v_" + std::to_string(il));

    anet_tensor * k_full = anet_concat(ctx0, old_k, k_new, 1); // [.., prefix+N]
    anet_tensor * v_full = anet_concat(ctx0, old_v, v_new, 1);

    // next batch's prefix: the last (W-1) frames of this batch
    state_out.push_back({"tfm_k_" + std::to_string(il),
        anet_cont(ctx0, anet_view_2d(ctx0, k_full, k_full->ne[0], prefix, k_full->nb[1], (size_t) N * k_full->nb[1]))});
    state_out.push_back({"tfm_v_" + std::to_string(il),
        anet_cont(ctx0, anet_view_2d(ctx0, v_full, v_full->ne[0], prefix, v_full->nb[1], (size_t) N * v_full->nb[1]))});

    // banded causal mask: key j is visible to query i iff 0 <= (prefix+i) - j < W
    anet_tensor * pos_k = anet_reshape_2d(ctx0, anet_arange(ctx0, 0.0f, (float) total_kv, 1.0f), total_kv, 1);
    anet_tensor * pos_q = anet_reshape_2d(ctx0, anet_arange(ctx0, (float) prefix, (float) (prefix + N), 1.0f), 1, N);
    anet_tensor * pos_q_grid = anet_repeat_4d(ctx0, pos_q, total_kv, N, 1, 1);
    anet_tensor * diff = anet_sub(ctx0, pos_q_grid, pos_k); // [total_kv, N]

    anet_tensor * causal_keep = anet_step(ctx0, anet_scale_bias(ctx0, diff, 1.0f, 0.5f));            // diff >= 0
    anet_tensor * in_window   = anet_step(ctx0, anet_scale_bias(ctx0, diff, -1.0f, (float) W - 0.5f)); // diff < W
    anet_tensor * keep = anet_mul(ctx0, causal_keep, in_window);

    // on a cold start, key j is real state only when j >= prefix - tfm_pos, mask out the rest
    anet_tensor * warm = anet_step(ctx0, anet_scale_bias(ctx0, anet_add(ctx0, pos_k, base),
                                                         1.0f, 0.5f - (float) prefix)); // j + pos > prefix - 0.5
    keep = anet_mul(ctx0, keep, warm);

    anet_tensor * mask = anet_reshape_4d(ctx0, anet_log(ctx0, keep), total_kv, N, 1, 1); // 0 = keep, -inf = masked
    if (flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED) {
        mask = anet_cast(ctx0, mask, ANET_TYPE_F16);
    }

    anet_tensor * q_cur = anet_reshape_4d(ctx0, q, d_head, n_head, N, 1);
    anet_tensor * k_cur = anet_reshape_4d(ctx0, k_full, d_head, n_head_kv, total_kv, 1);
    anet_tensor * v_cur = anet_reshape_4d(ctx0, v_full, d_head, n_head_kv, total_kv, 1);

    anet_tensor * attn_out = build_attn(layer.o_w, layer.o_b, q_cur, k_cur, v_cur, mask, kq_scale, il);
    if (layer.ls_1_w) {
        attn_out = anet_mul(ctx0, attn_out, layer.ls_1_w);
    }
    cur = anet_add(ctx0, residual, attn_out);

    anet_tensor * residual2 = cur;
    anet_tensor * h2 = anet_rms_norm(ctx0, cur, hparams.wav_tfm_eps);
    h2 = anet_mul(ctx0, h2, layer.ln_2_w);

    anet_tensor * gate = anet_mul_mat(ctx0, layer.ff_gate_w, h2);
    anet_tensor * up   = anet_mul_mat(ctx0, layer.ff_up_w, h2);
    anet_tensor * gu   = anet_swiglu_split(ctx0, gate, up);
    anet_tensor * down = anet_mul_mat(ctx0, layer.ff_down_w, gu);
    if (layer.ls_2_w) {
        down = anet_mul(ctx0, down, layer.ls_2_w);
    }
    return anet_add(ctx0, residual2, down);
}

// dwconv -> LayerNorm -> pwconv1 -> GELU -> pwconv2 -> layer scale -> residual
// x: [T, C] T-first; LayerNorm/pwconv need C on ne0, so this transposes in and back out
anet_tensor * mtmd_graph_qwen3tts_gen::code2wav::convnext_block(anet_tensor * x, const mtmd_code2wav::upsample_block & blk, const std::string & state_prefix) const {
    anet_tensor * residual = x;

    anet_tensor * h = causal_conv1d_dw(x, blk.dwconv_w, blk.dwconv_b, state_prefix + "_dwconv"); // [T, C]
    anet_tensor * hc = anet_cont(ctx0, anet_transpose(ctx0, h)); // [C, T]

    hc = anet_norm(ctx0, hc, 1e-6f);
    hc = anet_mul(ctx0, hc, blk.norm_w);
    hc = anet_add(ctx0, hc, blk.norm_b);

    anet_tensor * g = anet_mul_mat(ctx0, blk.pw1_w, hc);
    g = anet_add(ctx0, g, blk.pw1_b);
    g = gelu_erf ? anet_gelu_erf(ctx0, g) : anet_gelu(ctx0, g);
    g = anet_mul_mat(ctx0, blk.pw2_w, g);
    g = anet_add(ctx0, g, blk.pw2_b);
    g = anet_mul(ctx0, g, blk.gamma);

    anet_tensor * g_t = anet_cont(ctx0, anet_transpose(ctx0, g)); // back to [T, C]
    return anet_add(ctx0, residual, g_t);
}

// SnakeBeta -> dilated causal conv (k=7) -> SnakeBeta -> pointwise causal conv (k=1) -> residual.
// x: [T, C]. returns [T, C].
anet_tensor * mtmd_graph_qwen3tts_gen::code2wav::dac_res_unit(anet_tensor * x, const mtmd_code2wav::dac_res & res, int dilation, const std::string & state_name) const {
    anet_tensor * residual = x;
    anet_tensor * h = snake(x, res.act1_alpha, res.act1_beta);
    h = causal_conv1d(h, res.conv1_w, res.conv1_b, dilation, state_name);
    h = snake(h, res.act2_alpha, res.act2_beta);
    h = causal_conv1d(h, res.conv2_w, res.conv2_b, 1, ""); // k=1, no left-context needed
    return anet_add(ctx0, residual, h);
}

// RVQ codes -> raw PCM for a batch of N = sliding_window frames
anet_tensor * mtmd_graph_qwen3tts_gen::code2wav::decode(anet_tensor * inp_codes) const {
    const auto & c2w = model.c2w;

    // 1. quantizer decode: N frames of 16 codes -> [512, N] (C-first)
    anet_tensor * hidden = quant_decode(inp_codes);

    // 2. pre_conv: [512, N] -> T-first [N, 512] -> causal conv k=3 -> [N, 1024]
    anet_tensor * x = anet_cont(ctx0, anet_transpose(ctx0, hidden)); // [N, 512]
    x = causal_conv1d(x, c2w.pre_conv_w, c2w.pre_conv_b, 1, "pre_conv"); // [N, 1024]
    cb(x, "wav_pre_conv_out", -1);

    // 3. pre_transformer: back to C-first [1024, N], project down, run the layers, project back up
    anet_tensor * cur = anet_cont(ctx0, anet_transpose(ctx0, x)); // [1024, N]
    cur = anet_mul_mat(ctx0, c2w.tfm_in_proj_w, cur);
    cur = anet_add(ctx0, cur, c2w.tfm_in_proj_b); // [512 (tfm hidden), N]

    for (int il = 0; il < hparams.wav_tfm_n_layer; il++) {
        cur = tfm_layer_forward(cur, c2w.tfm_layers[il], il);
    }

    cur = anet_rms_norm(ctx0, cur, hparams.wav_tfm_eps);
    cur = anet_mul(ctx0, cur, c2w.tfm_output_norm_w);
    cur = anet_mul_mat(ctx0, c2w.tfm_out_proj_w, cur);
    cur = anet_add(ctx0, cur, c2w.tfm_out_proj_b); // [1024, N]
    cb(cur, "wav_tfm_out", -1);

    // 4. upsample: 2x (causal ConvTranspose1d, stride 2 + ConvNeXt block), back to T-first
    // kernel == stride here, so there is no overlap tail to persist
    x = anet_cont(ctx0, anet_transpose(ctx0, cur)); // [N, 1024]
    for (size_t il = 0; il < c2w.upsample.size(); il++) {
        const auto & up = c2w.upsample[il];
        x = causal_conv_transpose1d(x, up.conv_w, up.conv_b, 2, "");
        x = convnext_block(x, up, "up" + std::to_string(il));
        cb(x, "wav_upsample_out", (int) il);
    }

    // 5. DAC decoder: conv_pre -> n blocks (SnakeBeta -> ConvTranspose1d -> 3 res units) -> conv_post
    static constexpr int DAC_DILATIONS[3] = { 1, 3, 9 };

    x = causal_conv1d(x, c2w.dac_entry_w, c2w.dac_entry_b, 1, "dac_entry");
    cb(x, "wav_dac_entry_out", -1);

    for (size_t il = 0; il < c2w.dac.size(); il++) {
        const auto & blk = c2w.dac[il];
        const int stride = (int) (blk.conv_w->ne[0] / 2); // kernel == 2*stride for all 4 blocks
        const std::string blk_name = "dac" + std::to_string(il);
        x = snake(x, blk.snake_alpha, blk.snake_beta);
        x = causal_conv_transpose1d(x, blk.conv_w, blk.conv_b, stride, blk_name + "_tail");
        for (size_t ir = 0; ir < blk.res.size(); ir++) {
            x = dac_res_unit(x, blk.res[ir], DAC_DILATIONS[ir], blk_name + "_res" + std::to_string(ir));
        }
        cb(x, "wav_dac_block_out", (int) il);
    }

    x = snake(x, c2w.dac_post_snake_alpha, c2w.dac_post_snake_beta);
    x = causal_conv1d(x, c2w.dac_post_conv_w, c2w.dac_post_conv_b, 1, "dac_post_conv"); // [n_samples, 1]

    x = anet_clamp(ctx0, x, -1.0f, 1.0f);
    x = anet_reshape_1d(ctx0, x, x->ne[0]);
    cb(x, "wav_audio_out", -1);
    return x;
}

// code2wav's persisted state buffers: RoPE position counter, K/V per pre_transformer layer,
// left-context/tail per stateful conv. shape lookup only, no graph needed
std::vector<c2w_state_slot> list_c2w_state_slots(const mtmd_hparams & hparams, const mtmd_model & model) {
    const auto & c2w = model.c2w;
    std::vector<c2w_state_slot> slots;

    if (c2w.dac_entry_w == nullptr) {
        return slots; // not a code2wav model, it keeps no state between calls
    }

    slots.push_back({"tfm_pos", 1, 1});

    // prefix is (W-1) frames, the batch itself gives the other N=W frames (see tfm_layer_forward)
    const int64_t d_head = c2w.tfm_layers[0].q_w->ne[1] / hparams.wav_tfm_n_head;
    const int64_t kv_ch  = d_head * hparams.wav_tfm_n_head_kv;
    const int64_t prefix = hparams.wav_tfm_swa - 1;
    for (int il = 0; il < hparams.wav_tfm_n_layer; il++) {
        slots.push_back({"tfm_k_" + std::to_string(il), kv_ch, prefix});
        slots.push_back({"tfm_v_" + std::to_string(il), kv_ch, prefix});
    }

    if (c2w.pre_conv_w) {
        slots.push_back({"pre_conv", c2w.pre_conv_w->ne[0] - 1, c2w.pre_conv_w->ne[1]});
    }

    for (size_t il = 0; il < c2w.upsample.size(); il++) {
        const auto & up = c2w.upsample[il];
        slots.push_back({"up" + std::to_string(il) + "_dwconv", up.dwconv_w->ne[0] - 1, up.dwconv_w->ne[2]});
    }

    slots.push_back({"dac_entry", c2w.dac_entry_w->ne[0] - 1, c2w.dac_entry_w->ne[1]});

    static constexpr int DAC_DILATIONS[3] = { 1, 3, 9 };
    for (size_t il = 0; il < c2w.dac.size(); il++) {
        const auto & blk = c2w.dac[il];
        const int64_t stride = blk.conv_w->ne[0] / 2; // kernel == 2*stride for all 4 blocks
        const std::string blk_name = "dac" + std::to_string(il);
        slots.push_back({blk_name + "_tail", stride, blk.conv_w->ne[1]});
        for (size_t ir = 0; ir < blk.res.size(); ir++) {
            const auto & res = blk.res[ir];
            slots.push_back({blk_name + "_res" + std::to_string(ir),
                              (res.conv1_w->ne[0] - 1) * DAC_DILATIONS[ir], res.conv1_w->ne[1]});
        }
    }

    slots.push_back({"dac_post_conv", c2w.dac_post_conv_w->ne[0] - 1, c2w.dac_post_conv_w->ne[1]});

    return slots;
}

// x: [dim, T], codebook: [dim, n_entries] -> [T] index of the nearest entry
anet_tensor * mtmd_graph_qwen3tts_gen::nearest_code(anet_context * ctx0, anet_tensor * x, anet_tensor * codebook) {
    // argmin |x - e|^2 = argmax 2 x.e - |e|^2
    anet_tensor * dots  = anet_mul_mat(ctx0, codebook, x);                // [n_entries, T]
    anet_tensor * norms = anet_sum_rows(ctx0, anet_sqr(ctx0, codebook));  // [1, n_entries]
    norms = anet_reshape_2d(ctx0, norms, norms->ne[1], 1);                // [n_entries, 1]
    return anet_argmax(ctx0, anet_sub(ctx0, anet_scale(ctx0, dots, 2.0f), norms));
}

std::vector<anet_tensor *> mtmd_graph_qwen3tts_gen::rvq_encode(anet_context * ctx0, anet_tensor * x_first, anet_tensor * cb_first,
                                                                anet_tensor * x_rest, anet_tensor * cb_rest) {
    std::vector<anet_tensor *> codes;
    codes.push_back(nearest_code(ctx0, x_first, cb_first));

    const int64_t n_rest = cb_rest->ne[2];
    anet_tensor * residual = x_rest;
    for (int64_t i = 0; i < n_rest; i++) {
        anet_tensor * codebook = anet_view_2d(ctx0, cb_rest, cb_rest->ne[0], cb_rest->ne[1], cb_rest->nb[1], (size_t) i * cb_rest->nb[2]);
        anet_tensor * code = nearest_code(ctx0, residual, codebook);
        codes.push_back(code);
        if (i + 1 < n_rest) {
            residual = anet_sub(ctx0, residual, anet_get_rows(ctx0, codebook, code));
        }
    }
    return codes;
}

// the mimi encoder of the speech tokenizer, then its RVQ: one semantic codebook and n_acoustic acoustic ones
anet_cgraph * mtmd_graph_qwen3tts_gen::build_ref_encoder() {
    // the waveform comes in as a single-row "mel", [n_samples, 1]
    anet_tensor * inp_raw = build_inp_raw(1);
    anet_tensor * cur = anet_reshape_2d(ctx0, inp_raw, inp_raw->ne[0], inp_raw->ne[1]);

    mtmd_graph_pockettts_seanet seanet(*this);
    seanet.f32_im2col        = true;
    seanet.pad_replicate_end = true;

    // the checkpoint is in the transformers layout, so rope rotates halves (neox)
    mtmd_graph_pockettts_spkenc mimi(*this);
    mimi.tfm_n_head     = ref_enc_n_head;
    mimi.tfm_eps        = ref_enc_eps;
    mimi.tfm_rope_theta = ref_enc_rope_theta;
    mimi.tfm_rope_type  = ANET_ROPE_TYPE_NEOX;
    mimi.tfm_ffn_type   = FFN_GELU_ERF;

    cur = mimi.encode(seanet, cur, model.ref_enc_layers);
    cur = anet_cont(ctx0, anet_transpose(ctx0, cur)); // [512, T]

    const std::vector<anet_tensor *> codes = rvq_encode(ctx0, build_mm(model.ref_quant_first_in_w, cur), model.ref_quant_first_cb,
                                                        build_mm(model.ref_quant_rest_in_w, cur), model.ref_quant_rest_cb);
    const int64_t n_acoustic = model.ref_quant_rest_cb->ne[2];

    // talker input rows of the reference frames: codebook 0 from the talker table, the rest from the code predictor's
    anet_tensor * rows = anet_get_rows(ctx0, model.gen_code_out_embd_w, codes[0]);
    for (int64_t g = 1; g <= n_acoustic; g++) {
        anet_tensor * embd = anet_view_2d(ctx0, model.gen_code_embd_w, model.gen_code_embd_w->ne[0], model.gen_code_embd_w->ne[1],
                                          model.gen_code_embd_w->nb[1], (size_t) (g - 1) * model.gen_code_embd_w->nb[2]);
        rows = anet_add(ctx0, rows, anet_get_rows(ctx0, embd, codes[(size_t) g]));
    }

    for (size_t g = 0; g < codes.size(); g++) {
        anet_set_name(codes[g], ("out_ref_code_" + std::to_string(g)).c_str());
        anet_set_output(codes[g]);
        anet_build_forward_expand(gf, codes[g]);
    }
    anet_set_name(rows, "out_ref_rows");
    anet_set_output(rows);
    anet_build_forward_expand(gf, rows);
    return gf;
}

// both sub-graphs are always built, so the topology stays constant
// anet_build_forward_select() then picks the one that actually runs
anet_cgraph * mtmd_graph_qwen3tts_gen::build() {
    if (gen_process == MTMD_SUBCTX_GEN_PROCESS_TOKENIZE) {
        return build_ref_encoder();
    }

    ANET_ASSERT(n_batch == 1); // this module only ever processes one frame at a time

    int idx;
    switch (gen_process) {
        case MTMD_SUBCTX_GEN_PROCESS_GEN_CODE: idx = 0; break;
        case MTMD_SUBCTX_GEN_PROCESS_GEN_WAV:  idx = 1; break;
        default: ANET_ABORT("unknown gen_process");
    }

    // ---- MTMD_SUBCTX_GEN_PROCESS_GEN_CODE: backbone hidden state -> 16 RVQ codes + next-step embd ----
    // not build_inp_raw(), a GEN_WAV call's `img` has no hidden-state data
    anet_tensor * h_state = anet_new_tensor_1d(ctx0, ANET_TYPE_F32, n_mmproj_embd);
    anet_set_name(h_state, "inp_raw"); // must keep this exact name, mtmd_subcontext::encode() sets it by name
    anet_set_input(h_state);

    anet_tensor * code0 = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, 1);
    anet_set_name(code0, "inp_code0");
    anet_set_input(code0);

    anet_tensor * code0_embd = anet_get_rows(ctx0, model.gen_code_out_embd_w, code0);
    code0_embd = anet_reshape_1d(ctx0, code0_embd, code0_embd->ne[0]);
    cb(code0_embd, "code0_embd", -1);

    const int64_t n_acoustic = model.gen_code_head_w->ne[2]; // 15
    const int     n_codes    = (int) n_acoustic + 1;         // 16
    const int64_t n_kv_pad   = n_codes;
    const int     n_layer    = (int) model.layers.size();
    const int     n_head     = hparams.n_head;
    const int     n_head_kv  = hparams.n_head_kv;
    const int64_t d_head     = model.layers[0].q_w->ne[1] / n_head;

    // zero-filled per layer k/v caches, so masked-out rows can't hold garbage
    std::vector<anet_tensor *> k_cache(n_layer), v_cache(n_layer);
    for (int il = 0; il < n_layer; il++) {
        k_cache[il] = anet_fill(ctx0, anet_new_tensor_2d(ctx0, ANET_TYPE_F32, d_head * n_head_kv, n_kv_pad), 0.0f);
        v_cache[il] = anet_fill(ctx0, anet_new_tensor_2d(ctx0, ANET_TYPE_F32, d_head * n_head_kv, n_kv_pad), 0.0f);
    }

    code_gen cg(*this, top_k, top_p);

    anet_tensor * out_code_cache = anet_new_tensor_2d(ctx0, ANET_TYPE_I32, 1, n_codes);
    out_code_cache = cg.cache_set(out_code_cache, 0, code0);

    anet_tensor * inp_rand0 = anet_new_tensor_1d(ctx0, ANET_TYPE_F32, 1);
    anet_set_name(inp_rand0, "inp_rand_0");
    anet_set_input(inp_rand0);

    cg.prefill(k_cache, v_cache, out_code_cache, h_state, code0_embd, inp_rand0);

    for (int g = 1; g < n_acoustic; g++) {
        anet_tensor * inp_rand = anet_new_tensor_1d(ctx0, ANET_TYPE_F32, 1);
        anet_set_name(inp_rand, ("inp_rand_" + std::to_string(g)).c_str());
        anet_set_input(inp_rand);
        out_code_cache = cg.step(k_cache, v_cache, out_code_cache, inp_rand, g);
    }

    // output 1: this frame's 16 sampled codes, for the caller's code2wav window
    anet_tensor * out_codes = anet_cont(ctx0, out_code_cache);
    anet_set_name(out_codes, "out_codes");
    anet_set_output(out_codes);

    // output 2: sum of all 16 codebook embeddings, fed back to the talker for the next frame
    anet_tensor * out_embd = code0_embd;
    for (int g = 1; g <= n_acoustic; g++) {
        anet_tensor * code_g = anet_view_1d(ctx0, out_code_cache, 1, (size_t) g * out_code_cache->nb[1]);

        anet_tensor * embd_g = anet_view_2d(ctx0, model.gen_code_embd_w, model.gen_code_embd_w->ne[0], model.gen_code_embd_w->ne[1],
                                            model.gen_code_embd_w->nb[1], (size_t) (g - 1) * model.gen_code_embd_w->nb[2]);
        anet_tensor * e = anet_get_rows(ctx0, embd_g, code_g);
        e = anet_reshape_1d(ctx0, e, e->ne[0]);

        out_embd = anet_add(ctx0, out_embd, e);
    }
    out_embd = anet_reshape_2d(ctx0, out_embd, out_embd->ne[0], 1);
    cb(out_embd, "gen_audio_out", -1);

    // ---- MTMD_SUBCTX_GEN_PROCESS_GEN_WAV: 16 RVQ codes -> raw PCM ----
    const int n_frames = hparams.wav_tfm_swa; // frames per batch, == the attention window

    anet_tensor * inp_codes = anet_new_tensor_2d(ctx0, ANET_TYPE_I32, n_frames, n_codes);
    anet_set_name(inp_codes, "inp_codes");
    anet_set_input(inp_codes);

    code2wav c2w(*this);
    for (const auto & slot : list_c2w_state_slots(hparams, model)) {
        anet_tensor * t = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, slot.ne0, slot.ne1);
        anet_set_name(t, ("state_in_" + slot.name).c_str());
        anet_set_input(t);
        c2w.state_in[slot.name] = t;
    }

    anet_tensor * out_audio = c2w.decode(inp_codes);
    anet_set_name(out_audio, "out_audio");
    anet_set_output(out_audio);

    for (auto & slot : c2w.state_out) {
        anet_set_name(slot.second, ("state_out_" + slot.first).c_str());
        anet_set_output(slot.second);
    }

    // out_embd goes last, mtmd_subcontext::encode() reads it back via anet_graph_node(gf, -1)
    anet_tensor * outs[2];
    outs[0] = out_codes; outs[1] = out_audio;
    anet_build_forward_select(gf, outs, 2, idx);
    for (auto & slot : c2w.state_out) {
        outs[0] = out_codes; outs[1] = slot.second;
        anet_build_forward_select(gf, outs, 2, idx);
    }
    outs[0] = out_embd; outs[1] = out_audio;
    anet_build_forward_select(gf, outs, 2, idx);

    return gf;
}
