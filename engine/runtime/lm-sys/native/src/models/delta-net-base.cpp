#include "models.h"

#include "lm-impl.h"
#include "lm-memory-recurrent.h"

// utility to get one slice from the third dimension
// input dim:  [x, y, c, b]
// output dim: [x, y, 1, b]
static anet_tensor * get_slice_2d(anet_context * ctx0, anet_tensor * t, int64_t c) {
    return anet_view_4d(ctx0, t, t->ne[0], t->ne[1], 1, t->ne[3],
        t->nb[1], t->nb[2], t->nb[3], t->nb[2] * c);
}

llm_build_delta_net_base::llm_build_delta_net_base(const llm_graph_params & params) : llm_graph_context(params) {}

std::pair<anet_tensor *, anet_tensor *> llm_build_delta_net_base::build_delta_net_chunking(
        anet_tensor * q,
        anet_tensor * k,
        anet_tensor * v,
        anet_tensor * g,
        anet_tensor * b,
        anet_tensor * s,
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const bool kda = (g->ne[0] == S_k && g->ne[1] == H_k);

    ANET_ASSERT(S_k == S_v);
    ANET_ASSERT(H_v % H_k == 0);

    ANET_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    ANET_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    ANET_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    ANET_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    ANET_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    ANET_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    ANET_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    const float scale = 1.0f / sqrtf(S_k);

    q = anet_scale(ctx0, q, scale);

    cb(q, "q_in", il);
    cb(k, "k_in", il);
    cb(v, "v_in", il);
    cb(b, "b_in", il);
    cb(g, "g_in", il);

    q = anet_permute(ctx0, q, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    k = anet_permute(ctx0, k, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    v = anet_permute(ctx0, v, 0, 2, 1, 3); // [S_v, n_tokens, H_v, n_seqs]
    g = anet_permute(ctx0, g, 0, 2, 1, 3); // [g_0, n_tokens, H_v, n_seqs]
    b = anet_permute(ctx0, b, 0, 2, 1, 3); // [  1, n_tokens, H_v, n_seqs]

    const int CS = kda ? 16 : 64; // chunk size

    const int pad = (CS - n_tokens % CS) % CS;
    const int n_chunks = (n_tokens + pad) / CS;

    q = anet_pad(ctx0, q, 0, pad, 0, 0);
    k = anet_pad(ctx0, k, 0, pad, 0, 0);
    v = anet_pad(ctx0, v, 0, pad, 0, 0);
    g = anet_pad(ctx0, g, 0, pad, 0, 0);
    b = anet_pad(ctx0, b, 0, pad, 0, 0);

    anet_tensor * v_b = anet_mul(ctx0, v, b);
    anet_tensor * k_b = anet_mul(ctx0, k, b);

    cb(v_b, "v_b", il);
    cb(k_b, "k_b", il);

    q   = anet_reshape_4d(ctx0, q,   S_k, CS, n_chunks, H_k * n_seqs);
    k   = anet_reshape_4d(ctx0, k,   S_k, CS, n_chunks, H_k * n_seqs);
    k_b = anet_reshape_4d(ctx0, k_b, S_k, CS, n_chunks, H_v * n_seqs);
    v   = anet_reshape_4d(ctx0, v,   S_v, CS, n_chunks, H_v * n_seqs);
    v_b = anet_reshape_4d(ctx0, v_b, S_v, CS, n_chunks, H_v * n_seqs);

    g = anet_reshape_4d(ctx0, g, g->ne[0], CS, n_chunks, H_v * n_seqs);
    b = anet_reshape_4d(ctx0, b, 1,        CS, n_chunks, H_v * n_seqs);

    // [CS, g_0, n_chunks, H_v * n_seqs]
    // TODO: extend anet_cumsum with axis parameter to avoid transpose
    anet_tensor * g_cs = anet_cumsum(ctx0, anet_cont(ctx0, anet_transpose(ctx0, g)));
    cb(g_cs, "g_cs", il);

    anet_tensor * kb = nullptr;
    anet_tensor * kq = nullptr;
    if (kda) {
        const int64_t CHB = n_chunks * H_k * n_seqs;

        anet_tensor * g_cs_i = anet_reshape_4d(ctx0, g_cs, CS, 1, S_k, CHB);  // [chunk_size, 1, S_k, CHB]
        anet_tensor * g_cs_j = anet_reshape_4d(ctx0, g_cs, 1, CS, S_k, CHB);  // [1, chunk_size, S_k, CHB]

        g_cs_j = anet_repeat_4d(ctx0, g_cs_j, CS, CS, S_k, CHB);  // [1, chunk_size, S_k, CHB] -> [chunk_size, chunk_size, S_k, CHB]

        // decay_mask [chunk_size,chunk_size,S_k,CHB]
        anet_tensor * decay_mask;
        decay_mask = anet_sub(ctx0, g_cs_j, g_cs_i);
        decay_mask = anet_tri(ctx0, decay_mask, ANET_TRI_TYPE_LOWER_DIAG);
        decay_mask = anet_exp(ctx0, decay_mask);
        cb(decay_mask, "decay_mask", il);

        // decay_mask [S_k,BT_j,BT_i,CHB] *Note* second and third chunk_sizes are switched
        decay_mask = anet_cont_4d(ctx0, anet_permute(ctx0, decay_mask, 2, 1, 0, 3), S_k, CS, CS, CHB);

        anet_tensor * k_b_i = anet_reshape_4d(ctx0, k_b, S_k, CS,  1, CHB);
        anet_tensor * k_j   = anet_reshape_4d(ctx0, k,   S_k,  1, CS, CHB);
        anet_tensor * q_i   = anet_reshape_4d(ctx0, q,   S_k, CS,  1, CHB);

        anet_tensor * decay_k_b_i = anet_mul(ctx0, decay_mask, k_b_i);
        anet_tensor * decay_q_i   = anet_mul(ctx0, decay_mask, q_i);

        // decay_k_b_i [S,BT,BT,CHB] @ k_j [S,1,BT,CHB] = Akk [BT,1,BT,CHB]
        kb = anet_mul_mat(ctx0, decay_k_b_i, k_j);
        kq = anet_mul_mat(ctx0, decay_q_i,   k_j);

        kb = anet_cont(ctx0, anet_transpose(ctx0, anet_reshape_4d(ctx0, kb, CS, CS, n_chunks, H_v * n_seqs)));
        kq = anet_cont(ctx0, anet_transpose(ctx0, anet_reshape_4d(ctx0, kq, CS, CS, n_chunks, H_v * n_seqs)));
    } else {
        anet_tensor * g_cs_i = g_cs;
        anet_tensor * g_cs_j = anet_reshape_4d(ctx0, g_cs, 1, CS, n_chunks, H_v * n_seqs);

        g_cs_j = anet_repeat_4d(ctx0, g_cs_j, CS, CS, n_chunks, H_v * n_seqs);

        // [CS, CS, n_chunks, H_v * n_seqs]
        anet_tensor * decay_mask;
        decay_mask = anet_sub(ctx0, g_cs_j, g_cs_i);
        decay_mask = anet_tri(ctx0, decay_mask, ANET_TRI_TYPE_LOWER_DIAG);
        decay_mask = anet_exp(ctx0, decay_mask);
        cb(decay_mask, "decay_mask", il);

        // [CS, CS, n_chunks, H_k * n_seqs]
        kb = anet_mul_mat(ctx0, k,  k_b);
        kb = anet_mul    (ctx0, kb, decay_mask);

        // [CS, CS, n_chunks, H_k * n_seqs]
        kq = anet_mul_mat(ctx0, k, q);
        kq = anet_mul(ctx0, kq, decay_mask);
    }

    kq = anet_tri(ctx0, kq, ANET_TRI_TYPE_LOWER_DIAG);
    cb(kq, "kq", il);

    // [CS, CS, n_chunks, H_k * n_seqs]
    anet_tensor * attn;
    attn = anet_tri(ctx0, kb, ANET_TRI_TYPE_LOWER);
    cb(attn, "attn", il);

    anet_tensor * identity;
    identity = anet_view_1d(ctx0, attn, CS, 0);
    identity = anet_fill   (ctx0, identity, 1.0f);
    identity = anet_diag   (ctx0, identity);

    anet_tensor * lhs = anet_add(ctx0, attn, identity);
    cb(lhs, "dnet_add_ch_lhs", il);

    attn = anet_neg(ctx0, attn);
    cb(attn, "attn_pre_solve", il);

    anet_tensor * lin_solve = anet_solve_tri(ctx0, lhs, attn, true, true, false);
    attn = anet_add(ctx0, lin_solve, identity);
    cb(attn, "dnet_add_ch_attn_solved", il); // [CS, CS, n_chunks, H_k * n_seqs]

    // [S_v, CS, n_chunks, H_v * n_seqs]
    v = anet_mul_mat(ctx0, anet_cont(ctx0, anet_transpose(ctx0, v_b)), attn);

    // [CS, 1, n_chunks, H_v * n_seqs] KDA: [CS, S_k, n_chunks, H_v * n_seqs]
    anet_tensor * g_exp = anet_exp(ctx0, g_cs);

    k_b = anet_cont(ctx0, anet_transpose(ctx0, k_b));

    // [CS, S_k, n_chunks, H_k * n_seqs]
    anet_tensor * kbg = anet_mul(ctx0, k_b, g_exp);
    cb(kbg, "k_beta_g_exp", il);

    // [S_k, CS, n_chunks, H_k * n_seqs]
    anet_tensor * k_cd = anet_mul_mat(ctx0, kbg, attn);
    cb(k_cd, "k_cumdecay", il);

    // [1, CS, n_chunks, H_k * n_seqs] KDA: [S_k, CS, n_chunks, H_k * n_seqs]
    anet_tensor * g_exp_t = anet_cont(ctx0, anet_transpose(ctx0, g_exp));
    anet_tensor * q_g_exp = anet_mul(ctx0, q, g_exp_t);

    // vectorized calculation of key_gdiff
    // improved from the chunked version:
    //   g_last = torch.clamp(g_cum[:, :, -1], max=50.0).exp().unsqueeze(-1).unsqueeze(-1)
    //   g_diff = torch.clamp(g_cum[:, :, -1:] - g_cum, max=50.0).exp()
    //   key_gdiff = key * g_diff.unsqueeze(-1)
    //   kgdmulvnew = (key_gdiff).transpose(-1, -2) @ v_new
    //   last_recurrent_state = last_recurrent_state * g_last + kgdmulvnew

    // get last element in g_cumsum along CS dimension (ne0)
    // example: [[x, y, z, ..., last], ...] -> [[last], ...]
    // [1, 1, n_chunks, H_v * n_seqs] KDA: [1, S_k, n_chunks, H_v * n_seqs]
    anet_tensor * g_last = anet_view_4d(ctx0, g_cs, 1, g_cs->ne[1], g_cs->ne[2], g_cs->ne[3],
            g_cs->nb[1],
            g_cs->nb[2],
            g_cs->nb[3],
            anet_row_size(g_cs->type, g_cs->ne[0] - 1));
    cb(g_last, "g_last", il);

    // TODO: remove this cont when CUDA supports non-cont unary ops
    g_last = anet_cont(ctx0, g_last);

    // [1, 1, n_chunks, H_v * n_seqs] KDA: [S_k, 1, n_chunks, H_v * n_seqs]
    anet_tensor * g_last_exp_t = anet_transpose(ctx0, anet_exp(ctx0, g_last));
    cb(g_last_exp_t, "g_last_exp_t", il);

    // [CS, 1, n_chunks, H_v * n_seqs] KDA: [CS, S_k, n_chunks, H_v * n_seqs]
    anet_tensor * g_diff = anet_neg(ctx0, anet_sub(ctx0, g_cs, g_last));
    cb(g_diff, "g_diff", il);

    anet_tensor * g_diff_exp_t = anet_cont(ctx0, anet_transpose(ctx0, anet_exp(ctx0, g_diff)));

    // [S_k, CS, n_chunks, H_v * n_seqs]
    anet_tensor * kg = anet_mul(ctx0, k, g_diff_exp_t);
    cb(kg, "key_gdiff", il);

    // [CS, S_k, n_chunks, H_v * n_seqs]
    anet_tensor * kg_t = anet_cont(ctx0, anet_transpose(ctx0, kg));
    cb(kg_t, "key_gdiff_t", il);

    s = anet_reshape_4d(ctx0, s, S_v, S_v, 1, H_v * n_seqs);
    cb(s, "dnet_add_ch_state", il);

    // [CS, S_v, n_chunks, H_v * n_seqs]
    anet_tensor * v_t = anet_cont(ctx0, anet_transpose(ctx0, v));

    for (int64_t chunk = 0; chunk < n_chunks; chunk++) {
        anet_tensor * ch_k_cd    = get_slice_2d(ctx0, k_cd,    chunk); // [S_k,  CS, 1, H_k * n_seqs]
        anet_tensor * ch_v_t     = get_slice_2d(ctx0, v_t,     chunk); // [ CS, S_v, 1, H_v * n_seqs]
        anet_tensor * ch_kq      = get_slice_2d(ctx0, kq,      chunk); // [ CS,  CS, 1, H_k * n_seqs]
        anet_tensor * ch_q_g_exp = get_slice_2d(ctx0, q_g_exp, chunk); // [S_k,  CS, 1, H_k * n_seqs]
        anet_tensor * ch_kg_t    = get_slice_2d(ctx0, kg_t,    chunk); // [ CS, S_k, 1, H_v * n_seqs]

        // [CS, S_v, 1, H_v * n_seqs]
        anet_tensor * v_t_p = anet_mul_mat(ctx0, ch_k_cd, s);
        cb(v_t_p, "v_prime", il);

        // [CS, S_v, 1, H_v * n_seqs]
        anet_tensor * v_t_new = anet_sub(ctx0, ch_v_t, v_t_p);
        cb(v_t_new, "v_t_new", il);

        // [S_v, CS, 1, H_v * n_seqs]
        anet_tensor * v_attn = anet_mul_mat(ctx0, v_t_new, ch_kq);
        cb(v_attn, "v_attn", il);

        // [S_v, CS, 1, H_v * n_seqs]
        anet_tensor * attn_inter = anet_mul_mat(ctx0, s, ch_q_g_exp);
        cb(attn_inter, "attn_inter", il);

        // [S_v, CS, 1, H_v * n_seqs]
        anet_tensor * o_ch = anet_add(ctx0, attn_inter, v_attn);
        cb(o_ch, "dnet_add_ch_attn_out", il);

        v = anet_set_inplace(ctx0, v, o_ch, v->nb[1], v->nb[2], v->nb[3], chunk * v->nb[2]);

        // kgdmulvnew = (key_gdiff).transpose(-1, -2) @ v_new
        // TODO: head broadcast might not work here - probably will need a transpose
        anet_tensor * kgv = anet_mul_mat(ctx0, ch_kg_t, v_t_new); // [S_k, S_v, 1, H_k * n_seqs]

        // last_recurrent_state = last_recurrent_state * g_last + kgdmulvnew
        anet_tensor * ch_g_last_exp_t = get_slice_2d(ctx0, g_last_exp_t, chunk);

        s = anet_mul(ctx0, s, ch_g_last_exp_t);
        s = anet_add(ctx0, s, kgv);
        cb(s, "dnet_add_ch_state", il);
    }

    // truncate padded tokens
    anet_tensor * o = anet_view_4d(ctx0, v,
            S_v, n_tokens, H_v, n_seqs,
            anet_row_size(v->type, S_v),
            anet_row_size(v->type, S_v * CS * n_chunks),
            anet_row_size(v->type, S_v * CS * n_chunks * H_v), 0);
    o = anet_permute  (ctx0, o, 0, 2, 1, 3); // [S_v, H_v, n_tokens, n_seqs]
    s = anet_reshape_4d(ctx0, s, S_v, S_v, H_v, n_seqs);
    cb(s, "output_state", il);

    return {o, s};
}

std::pair<anet_tensor *, anet_tensor *> llm_build_delta_net_base::build_delta_net_autoregressive(
        anet_tensor * q,
        anet_tensor * k,
        anet_tensor * v,
        anet_tensor * g,
        anet_tensor * b, // beta
        anet_tensor * s, // state
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    ANET_ASSERT(n_tokens == 1);

    ANET_ASSERT(S_k == S_v);
    ANET_ASSERT(H_v % H_k == 0);

    ANET_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    ANET_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    ANET_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    ANET_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    ANET_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    ANET_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    ANET_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    const float scale = 1.0f / sqrtf(S_k);

    q = anet_scale(ctx0, q, scale);

    q = anet_permute(ctx0, q, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    k = anet_permute(ctx0, k, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    v = anet_permute(ctx0, v, 0, 2, 1, 3); // [S_v, n_tokens, H_v, n_seqs]

    cb(q, "q_in", il);
    cb(k, "k_in", il);
    cb(v, "v_in", il);
    cb(b, "b_in", il);
    cb(g, "g_in", il);

    // GDA: [1,  1,  H_v, n_seqs]
    // KDA: [1, S_k, H_v, n_seqs]
    g = anet_reshape_4d(ctx0, g, 1, g->ne[0], H_v, n_seqs);
    b = anet_reshape_4d(ctx0, b, 1,        1, H_v, n_seqs);

    // [S_v, S_v, H_v, n_seqs]
    g = anet_exp(ctx0, g);
    s = anet_mul(ctx0, s, g);

    // [1, S_v, H_v, n_seqs]
    anet_tensor * sk;
    sk = anet_mul     (ctx0, s, k);
    sk = anet_sum_rows(ctx0, sk);

    // [S_v, 1, H_v, n_seqs]
    anet_tensor * d;
    d = anet_sub(ctx0, v, anet_transpose(ctx0, sk));
    d = anet_mul(ctx0, d, b);

    // [1, S_v, H_v, n_seqs]
    anet_tensor * d_t;
    d_t = anet_transpose(ctx0, d);

    // [S_v, S_v, H_v, n_seqs]
    anet_tensor * kd;
    k  = anet_repeat(ctx0, k, s);
    kd = anet_mul   (ctx0, k, d_t);

    s = anet_add(ctx0, s, kd);

    cb(s, "dnet_add_ar_state", il);

    anet_tensor * s_q = anet_mul     (ctx0, s, q);
    anet_tensor * o   = anet_sum_rows(ctx0, s_q);

    o = anet_permute  (ctx0, o, 2, 0, 1, 3); // [S_v, H_v, n_tokens, n_seqs]

    return {o, s};
}

std::pair<anet_tensor *, anet_tensor *> llm_build_delta_net_base::build_delta_net_fused(
        anet_tensor * q,
        anet_tensor * k,
        anet_tensor * v,
        anet_tensor * g,
        anet_tensor * b,
        anet_tensor * s,
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    ANET_ASSERT(S_k == S_v);
    ANET_ASSERT(H_v % H_k == 0);

    ANET_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    ANET_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    ANET_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    ANET_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    ANET_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    ANET_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    ANET_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    // K=1: output carries the final state only. state s is 4D [S_v, S_v, H_v, n_seqs].
    anet_tensor * result = anet_gated_delta_net(ctx0, q, k, v, g, b, s, /*K=*/1);
    if (n_tokens == 1) {
        res->add_fused_node({LLM_FUSED_OP_GDN_AR, result, il});
    } else {
        res->add_fused_node({LLM_FUSED_OP_GDN_CH, result, il});
    }

    anet_tensor * output = anet_view_4d(ctx0, result,
            S_v, H_v, n_tokens, n_seqs,
            anet_row_size(result->type, S_v),
            anet_row_size(result->type, S_v * H_v),
            anet_row_size(result->type, S_v * H_v * n_tokens), 0);

    anet_tensor * new_state = anet_view_4d(ctx0, result,
            S_v, S_v, H_v, n_seqs,
            anet_row_size(result->type, S_v),
            anet_row_size(result->type, S_v * S_v),
            anet_row_size(result->type, S_v * S_v * H_v),
            anet_row_size(result->type, S_v * H_v * n_tokens * n_seqs));

    return {output, new_state};
}

std::pair<anet_tensor *, anet_tensor *> llm_build_delta_net_base::build_delta_net(
        anet_tensor * q,
        anet_tensor * k,
        anet_tensor * v,
        anet_tensor * g,
        anet_tensor * b,
        anet_tensor * s,
        int           il) {
    const int64_t n_seq_tokens = q->ne[2];

    if (n_seq_tokens == 1) {
        if (cparams.fused_gdn_ar) {
            return build_delta_net_fused(q, k, v, g, b, s, il);
        }
        return build_delta_net_autoregressive(q, k, v, g, b, s, il);
    }

    if (cparams.fused_gdn_ch) {
        return build_delta_net_fused(q, k, v, g, b, s, il);
    }

    return build_delta_net_chunking(q, k, v, g, b, s, il);
}

anet_tensor * llm_build_delta_net_base::build_conv_state(
        llm_graph_input_rs * inp,
        anet_tensor *        conv_states_all,
        anet_tensor *        qkv_mixed,
        int64_t              conv_kernel_size,
        int64_t              conv_channels,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head  = mctx_cur->get_head();
    const auto mem_size = mctx_cur->get_size();

    const int64_t n_seqs = ubatch.n_seqs;

    anet_tensor * conv_states = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
    cb(conv_states, "conv_states", il);

    conv_states = anet_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    cb(conv_states, "conv_states_reshaped", il);

    qkv_mixed = anet_transpose(ctx0, qkv_mixed);
    cb(qkv_mixed, "qkv_mixed_transposed", il);

    anet_tensor * conv_input = anet_concat(ctx0, conv_states, qkv_mixed, 0);
    cb(conv_input, "conv_input", il);

    const int64_t row_count = (conv_kernel_size - 1) * conv_channels;

    const size_t row_size  = anet_row_size(conv_states_all->type, row_count);

    if (cparams.n_rs_seq == 0) {
        const int64_t s_idx  = conv_input->ne[0] - conv_states->ne[0];
        const int64_t s_slot = 0;

        anet_tensor * conv_state_last =
            anet_view_3d(ctx0, conv_input,
                    conv_kernel_size - 1, conv_channels, n_seqs,
                    conv_input->nb[1], conv_input->nb[2],
                    anet_row_size(conv_input->type, s_idx));
        cb(conv_state_last, "conv_state_last", il);

        anet_tensor * conv_state_update =
            anet_view_2d(ctx0, conv_states_all,
                    row_count, n_seqs, conv_states_all->nb[1],
                    (s_slot * mem_size + kv_head) * row_size);
        cb(conv_state_update, "conv_state_update", il);

        anet_build_forward_expand(gf, anet_cpy(ctx0, conv_state_last, conv_state_update));
    } else {
        // [TAG_RECURRENT_ROLLBACK_SPLITS]
        // this logic assumes that the last (n_rs_seq + 1) tokens of a sequence in a batch are inside
        //   the same ubatch, which `split_equal()` guarantees via its n_keep_tail argument

        const int64_t K = (int64_t) cparams.n_rs_seq + 1;

        for (int64_t t = 1; t <= K; ++t) {
            const int64_t s_idx  = std::max<int64_t>(0, conv_input->ne[0] - conv_states->ne[0] - K + t);
            const int64_t s_slot = K - t;

            anet_tensor * conv_state_last =
                anet_view_3d(ctx0, conv_input,
                        conv_kernel_size - 1, conv_channels, n_seqs,
                        conv_input->nb[1], conv_input->nb[2],
                        anet_row_size(conv_input->type, s_idx));

            anet_tensor * conv_state_update =
                anet_view_2d(ctx0,
                        conv_states_all, row_count, n_seqs,
                        conv_states_all->nb[1],
                        (s_slot * mem_size + kv_head) * row_size);

            anet_build_forward_expand(gf, anet_cpy(ctx0, conv_state_last, conv_state_update));
        }
    }

    return conv_input;
}

anet_tensor * llm_build_delta_net_base::build_recurrent_attn(
        llm_graph_input_rs * inp,
        anet_tensor *        ssm_states_all,
        anet_tensor *        q,
        anet_tensor *        k,
        anet_tensor *        v,
        anet_tensor *        g,
        anet_tensor *        b,
        anet_tensor *        s,
        int                  il) {
    const auto * mctx_cur   = inp->mctx;
    const auto   kv_head    = mctx_cur->get_head();
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t S_v          = s->ne[0];
    const int64_t H_v          = s->ne[2];
    const int64_t n_seqs       = s->ne[3];
    const int64_t n_seq_tokens = q->ne[2];

    const bool keep = cparams.n_rs_seq > 0;

    if (!keep) {
        auto attn_out = build_delta_net(q, k, v, g, b, s, il);
        anet_tensor * output    = attn_out.first;
        anet_tensor * new_state = attn_out.second;
        cb(output, "attn_output", il);
        cb(new_state, "new_state", il);

        anet_build_forward_expand(gf,
                anet_cpy(ctx0, new_state,
                    anet_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                        kv_head * hparams.n_embd_s() * anet_element_size(ssm_states_all))));

        return output;
    }

    const int64_t D = S_v * S_v * H_v;
    const int64_t K = cparams.n_rs_seq + 1;

    // state s is 4D [S_v, S_v, H_v, n_seqs]; K snapshot slots are written into the output.
    anet_tensor * gdn_out = anet_gated_delta_net(ctx0, q, k, v, g, b, s, K);
    if (n_seq_tokens > 1) {
        res->add_fused_node({LLM_FUSED_OP_GDN_CH, gdn_out, il});
    } else {
        res->add_fused_node({LLM_FUSED_OP_GDN_AR, gdn_out, il});
    }

    const int64_t attn_score_elems    = S_v * H_v * n_seq_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H_v * n_seqs;

    anet_tensor * output = anet_view_4d(ctx0, gdn_out,
        S_v, H_v, n_seq_tokens, n_seqs,
        anet_row_size(gdn_out->type, S_v),
        anet_row_size(gdn_out->type, S_v * H_v),
        anet_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
        0);
    cb(output, "attn_output", il);

    const size_t row_size = hparams.n_embd_s() * anet_element_size(ssm_states_all);

    // op writes the last min(n_seq_tokens, K) snapshots; trailing slots are left unwritten
    const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);

    // write the produced snapshots into the recurrent cache (snapshot slot i -> rollback group i)
    anet_tensor * src = anet_view_3d(ctx0, gdn_out,
        D, n_seqs, n_written,
        anet_row_size(gdn_out->type, D),
        anet_row_size(gdn_out->type, state_size_per_snap),
        anet_row_size(gdn_out->type, attn_score_elems));

    anet_tensor * dst = anet_view_3d(ctx0, ssm_states_all,
        D, n_seqs, n_written,
        ssm_states_all->nb[1],
        (size_t) mem_size * row_size,
        (size_t) kv_head * row_size);

    anet_build_forward_expand(gf, anet_cpy(ctx0, src, dst));

    return output;
}
