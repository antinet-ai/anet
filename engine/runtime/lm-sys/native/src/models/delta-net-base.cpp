#include "models.h"

#include "lm-impl.h"
#include "lm-memory-recurrent.h"

llm_build_delta_net_base::llm_build_delta_net_base(const llm_graph_params & params) : llm_graph_context(params) {}

std::pair<anet_tensor *, anet_tensor *> llm_build_delta_net_base::build_delta_net(
        anet_tensor * q,
        anet_tensor * k,
        anet_tensor * v,
        anet_tensor * g,
        anet_tensor * b,
        anet_tensor * s) {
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

    // output carries the final state. state s is 4D [S_v, S_v, H_v, n_seqs].
    anet_tensor * result = anet_gated_delta_net_ext(ctx0, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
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

anet_tensor * llm_build_delta_net_base::build_conv_state(
        llm_graph_input_rs * inp,
        anet_tensor *        conv_states_all,
        anet_tensor *        qkv_mixed,
        int64_t              conv_kernel_size,
        int64_t              conv_channels,
        int                  il) {
    const int64_t n_seqs = ubatch.n_seqs;

    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, qkv_mixed, conv_kernel_size - 1, conv_channels, il);
    }

    anet_tensor * conv_states = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
    cb(conv_states, "conv_states", il);

    conv_states = anet_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    cb(conv_states, "conv_states_reshaped", il);

    // a BF16 input reads a BF16 copy of the F32 conv state
    if (conv_states->type != qkv_mixed->type) {
        conv_states = anet_cast(ctx0, conv_states, qkv_mixed->type);
    }

    qkv_mixed = anet_transpose(ctx0, qkv_mixed);
    cb(qkv_mixed, "qkv_mixed_transposed", il);

    anet_tensor * conv_input = anet_concat(ctx0, conv_states, qkv_mixed, 0);
    cb(conv_input, "conv_input", il);

    build_conv_state_store(inp, conv_states_all, conv_input, conv_kernel_size - 1, 0);

    return conv_input;
}

// qkv selects one third of the shared convolution state row: Q, K or V.
anet_tensor * llm_build_delta_net_base::build_kda_conv1d(
        llm_graph_input_rs * inp,
        anet_tensor *        conv_states_all,
        anet_tensor *        conv_states_seq,
        int64_t              qkv,
        anet_tensor *        x_proj,
        anet_tensor *        conv_w,
        int64_t              d_conv,
        int64_t              head_dim,
        int64_t              n_heads,
        int64_t              n_seq_tokens,
        int64_t              n_seqs,
        int                  il) {
    const int64_t d_inner         = head_dim * n_heads;
    const int64_t conv_state_size = (d_conv - 1) * d_inner;
    const int64_t n_embd_r_total  = 3 * conv_state_size;

    anet_tensor * x_3d = anet_reshape_3d(ctx0, x_proj, d_inner, n_seq_tokens, n_seqs);

    anet_tensor * conv_x = nullptr;
    if (cparams.rs_replay) {
        // the row holds the q, k and v conv histories one after the other
        conv_x = build_conv_state_replay(inp, conv_states_all, x_3d, d_conv - 1, d_inner, il, conv_states_seq, qkv);
    } else {
        anet_tensor * conv_state = anet_view_3d(ctx0, conv_states_seq, d_conv - 1, d_inner, n_seqs,
            (d_conv - 1)   * anet_element_size(conv_states_seq),
            n_embd_r_total * anet_element_size(conv_states_seq),
            qkv * conv_state_size * anet_element_size(conv_states_seq));

        conv_x = anet_concat(ctx0, conv_state, anet_transpose(ctx0, x_3d), 0);

        build_conv_state_store(inp, conv_states_all, conv_x, d_conv - 1,
            anet_row_size(conv_states_all->type, qkv * conv_state_size));
    }

    anet_tensor * conv_weight = anet_reshape_2d(ctx0, conv_w, d_conv, d_inner);
    anet_tensor * conv_out    = anet_ssm_conv(ctx0, conv_x, conv_weight);
    conv_out = anet_reshape_2d(ctx0, conv_out, d_inner, n_tokens);
    conv_out = anet_silu(ctx0, conv_out);

    return anet_reshape_4d(ctx0, conv_out, head_dim, n_heads, n_seq_tokens, n_seqs);
}

// [TAG_RECURRENT_REPLAY]
// rs_replay keeps one committed state per seq plus the inputs of the last ubatch when it is short enough to be rolled
// back (2 <= n_seq_tokens <= n_rs_seq + 1). The next ubatch first replays the pending tokens that seq_rm kept, commits
// the result and then runs its own tokens. Must match the rule in lm_memory_recurrent::find_slot.
// Every ubatch builds the same nodes, with or without pending tokens, so the allocation planned at reserve time
// stays valid and the scheduler never re-plans.
static bool rs_replay_keep(const lm_cparams & cparams, int64_t n_seq_tokens) {
    return n_seq_tokens >= 2 && n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1;
}

anet_tensor * llm_build_delta_net_base::build_conv_state_replay(
        llm_graph_input_rs * inp,
        anet_tensor *        conv_states_all,
        anet_tensor *        x,
        int64_t              n_conv,
        int64_t              channels,
        int                  il,
        anet_tensor *        hist_rows,
        int64_t              blk) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_hist       = n_conv + cparams.n_rs_seq + 1;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    ANET_ASSERT(conv_states_all->ne[0] % (channels*n_hist) == 0);
    const int64_t n_blk = conv_states_all->ne[0] / (channels*n_hist);

    ANET_ASSERT(blk >= 0 && blk < n_blk);
    ANET_ASSERT(x->ne[0] == channels && x->ne[1] == n_seq_tokens && x->ne[2] == n_seqs);
    ANET_ASSERT(n_conv <= inp->n_conv);

    if (hist_rows == nullptr) {
        hist_rows = build_rs(inp, conv_states_all, conv_states_all->ne[0], n_seqs);
    }
    ANET_ASSERT(hist_rows->ne[0] == conv_states_all->ne[0] && hist_rows->ne[1] == n_seqs);

    // channels first: [window | pending], the histories of a row one after the other
    anet_tensor * hist = nullptr;
    if (n_blk == 1) {
        hist = anet_reshape_3d(ctx0, hist_rows, channels, n_hist, n_seqs);
    } else {
        hist = anet_reshape_4d(ctx0, hist_rows, channels, n_hist, n_blk, n_seqs);
        hist = anet_view_3d(ctx0, hist, channels, n_hist, n_seqs, hist->nb[1], hist->nb[3], blk*hist->nb[2]);
    }
    cb(hist, "conv_hist", il);

    anet_tensor * win_cols = n_conv == inp->rep_cols_r->ne[0] ? inp->rep_cols_r : inp->rep_cols_p;
    ANET_ASSERT(win_cols && win_cols->ne[0] == n_conv);

    // [channels, n_conv + n_seq_tokens]: the window after the kept pending tokens, then the new tokens
    // (built channels first, a transposed concat is much slower than a concat and a transpose)
    anet_tensor * win = anet_get_rows(ctx0, hist, win_cols);
    if (win->type != x->type) {
        // a BF16 input reads a BF16 copy of the F32 window
        win = anet_cast(ctx0, win, x->type);
    }
    anet_tensor * cols = anet_concat(ctx0, win, x, 1);

    anet_tensor * conv_input = anet_cont(ctx0, anet_transpose(ctx0, cols));
    cb(conv_input, "conv_input", il);

    // keep: the new tokens stay pending behind the committed window, else commit the last n_conv columns
    const int64_t n_dst = rs_replay_keep(cparams, n_seq_tokens) ? n_conv + n_seq_tokens : n_conv;

    anet_tensor * tail = anet_view_3d(ctx0, cols, channels, n_dst, n_seqs, cols->nb[1], cols->nb[2],
            (n_conv + n_seq_tokens - n_dst)*cols->nb[1]);
    // the rows as [channels, n_blk*n_hist, cells], so that the view of the ubatch cells keeps their strides (-sm tensor)
    anet_tensor * hist_all = anet_reshape_3d(ctx0, conv_states_all, channels, n_blk*n_hist, conv_states_all->ne[1]);
    anet_tensor * hist_dst = anet_view_3d(ctx0, hist_all, channels, n_dst, n_seqs, hist_all->nb[1], hist_all->nb[2],
            kv_head*hist_all->nb[2] + blk*n_hist*hist_all->nb[1]);
    anet_build_forward_expand(gf, anet_cpy(ctx0, tail, hist_dst));

    return conv_input;
}

anet_tensor * llm_build_delta_net_base::build_recurrent_attn_replay(
        llm_graph_input_rs * inp,
        anet_tensor *        ssm_states_all,
        anet_tensor *        q,
        anet_tensor *        k,
        anet_tensor *        v,
        anet_tensor *        g,
        anet_tensor *        b,
        anet_tensor *        s,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    const int64_t S_k = k->ne[0];
    const int64_t H_k = k->ne[1];
    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const int64_t g0  = g->ne[0];

    const size_t row_size = anet_row_size(ssm_states_all->type, hparams.n_embd_s());

    const int64_t n_steps  = hparams.ssm_householder_count > 0 ? hparams.ssm_householder_count : 1;
    const int64_t n_tokens = v->ne[2];
    const int64_t n_pend   = (cparams.n_rs_seq + 1)*n_steps;

    ANET_ASSERT(n_tokens == n_seq_tokens*n_steps);

    // the pending inputs of the cells: k [S_k, H_k, n_pend], v [S_v, H_v, n_pend], gb [g0, H_v, 2*n_pend] (the gates,
    // then the betas). The views of the ubatch cells keep the strides of these 4D views, so that -sm tensor can split
    // them by heads
    anet_tensor * spk  = mctx_cur->get_spk_l(il);
    anet_tensor * spv  = mctx_cur->get_spv_l(il);
    anet_tensor * spgb = mctx_cur->get_spgb_l(il);

    anet_tensor * ck  = anet_reshape_4d(ctx0, spk,  S_k, H_k,   n_pend, spk->ne[1]);
    anet_tensor * cv  = anet_reshape_4d(ctx0, spv,  S_v, H_v,   n_pend, spv->ne[1]);
    anet_tensor * cgb = anet_reshape_4d(ctx0, spgb, g0,  H_v, 2*n_pend, spgb->ne[1]);

    const auto gather = [&](anet_tensor * rows, anet_tensor * c) {
        // the gdn op can store the new inputs into these rows while it replays them, so it reads a copy
        return anet_reshape_4d(ctx0, build_rs(inp, rows, rows->ne[0], n_seqs, nullptr, true), c->ne[0], c->ne[1], c->ne[2], n_seqs);
    };

    anet_tensor * pk  = gather(spk,  ck);
    anet_tensor * pv  = gather(spv,  cv);
    anet_tensor * pgb = gather(spgb, cgb);

    const bool keep = rs_replay_keep(cparams, n_seq_tokens);

    anet_tensor * state_dst = anet_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1], kv_head*row_size);

    // store the inputs of the new tokens as pending; only used when keep, a longer ubatch stores its first n_pend tokens
    const auto store_inputs = [&]() {
        const int64_t n_st = std::min(n_seq_tokens*n_steps, n_pend);

        const auto store = [&](anet_tensor * x, anet_tensor * c, int64_t t0) {
            anet_tensor * x_st = anet_view_4d(ctx0, x, x->ne[0], x->ne[1], n_st, n_seqs, x->nb[1], x->nb[2], x->nb[3], 0);
            anet_tensor * dst  = anet_view_4d(ctx0, c, x->ne[0], x->ne[1], n_st, n_seqs, c->nb[1], c->nb[2], c->nb[3],
                    kv_head*c->nb[3] + t0*c->nb[2]);
            anet_build_forward_expand(gf, anet_cpy(ctx0, x_st, dst));
        };

        store(k, ck,  0);
        store(v, cv,  0);
        store(g, cgb, 0);
        store(b, cgb, n_pend);
    };

    // the gdn op replays the kept pending tokens, then runs the new tokens
    anet_tensor * result = anet_gated_delta_net_ext(ctx0, q, k, v, g, b, s, pk, pv, pgb, inp->rep_n, keep);

    anet_tensor * output = anet_view_4d(ctx0, result, S_v, H_v, n_tokens, n_seqs,
            anet_row_size(result->type, S_v),
            anet_row_size(result->type, S_v*H_v),
            anet_row_size(result->type, S_v*H_v*n_tokens), 0);
    cb(output, "attn_output", il);

    // keep: the state after the replay, else the final state
    anet_tensor * new_state = anet_view_2d(ctx0, result, hparams.n_embd_s(), n_seqs,
            anet_row_size(result->type, hparams.n_embd_s()),
            anet_row_size(result->type, S_v*H_v*n_tokens*n_seqs));
    anet_build_forward_expand(gf, anet_cpy(ctx0, new_state, state_dst));

    store_inputs();

    return output;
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
    if (cparams.rs_replay) {
        return build_recurrent_attn_replay(inp, ssm_states_all, q, k, v, g, b, s, il);
    }

    // a rollback replays the kept tokens, the gdn op does not write state snapshots
    ANET_ASSERT(cparams.n_rs_seq == 0);

    const auto    kv_head = inp->mctx->get_head();
    const int64_t n_seqs  = s->ne[3];

    auto attn_out = build_delta_net(q, k, v, g, b, s);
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
