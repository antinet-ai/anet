#include "models.h"

#include "lm-memory-recurrent.h"

llm_build_lfm_base::llm_build_lfm_base(const llm_graph_params & params) : llm_graph_context(params) {}

anet_tensor * llm_build_lfm_base::build_lfm_shortconv(const lm_memory_recurrent_context * mctx_recr,
                                                      llm_graph_input_rs * inp_recr,
                                                      anet_tensor * cur,
                                                      int il) {
    const int64_t  n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t  n_seqs       = ubatch.n_seqs;
    ANET_ASSERT(n_seqs != 0);
    ANET_ASSERT(ubatch.equal_seqs());
    ANET_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    ANET_ASSERT(hparams.n_shortconv_l_cache > 1);
    const uint32_t d_conv = hparams.n_shortconv_l_cache - 1;
    const int64_t  n_embd = hparams.n_embd;

    auto * bcx = build_lora_mm(model.layers[il].shortconv.in_proj, cur);
    cb(bcx, "model.layers.{}.conv.in_proj", il);
    // {3*n_embd, n_tokens} => {3*n_embd, n_seq_tokens, n_seqs}
    bcx = anet_reshape_3d(ctx0, bcx, bcx->ne[0], n_seq_tokens, n_seqs);

    constexpr auto n_chunks = 3;
    ANET_ASSERT(bcx->ne[0] % n_chunks == 0);
    const auto chunk_size = bcx->ne[0] / n_chunks;
    auto *     b          = anet_view_3d(ctx0, bcx, chunk_size, bcx->ne[1], bcx->ne[2], bcx->nb[1], bcx->nb[2],
                                         0 * chunk_size * anet_element_size(bcx));
    auto *     c          = anet_view_3d(ctx0, bcx, chunk_size, bcx->ne[1], bcx->ne[2], bcx->nb[1], bcx->nb[2],
                                         1 * chunk_size * anet_element_size(bcx));
    auto *     x          = anet_view_3d(ctx0, bcx, chunk_size, bcx->ne[1], bcx->ne[2], bcx->nb[1], bcx->nb[2],
                                         2 * chunk_size * anet_element_size(bcx));

    auto * bx = anet_transpose(ctx0, anet_mul(ctx0, b, x));

    // read conv state
    auto * conv_state = mctx_recr->get_r_l(il);
    auto * conv_rs    = build_rs(inp_recr, conv_state, hparams.n_embd_r(), n_seqs);
    auto * conv       = anet_reshape_3d(ctx0, conv_rs, d_conv, n_embd, n_seqs);

    // causal prepends the state, non-causal pads symmetrically for a centered window
    if (hparams.causal_attn) {
        bx = anet_concat(ctx0, conv, bx, 0);
    } else {
        const int64_t pad = (hparams.n_shortconv_l_cache - 1) / 2;
        auto * left = anet_cont(ctx0,
            anet_view_3d(ctx0, conv, pad, n_embd, n_seqs, conv->nb[1], conv->nb[2], (d_conv - pad) * conv->nb[0]));
        bx = anet_pad_ext(ctx0, anet_concat(ctx0, left, bx, 0), 0, pad, 0, 0, 0, 0, 0, 0);
    }
    ANET_ASSERT(bx->ne[0] > conv->ne[0]);

    build_conv_state_store(inp_recr, conv_state, bx, d_conv, 0);

    auto * conv_kernel = model.layers[il].shortconv.conv;
    auto * conv_out    = anet_ssm_conv(ctx0, bx, conv_kernel);
    cb(conv_out, "model.layers.{}.conv.conv", il);

    auto * y = anet_mul(ctx0, c, conv_out);
    // {n_embd, n_seq_tokens, n_seqs} => {n_embd, n_tokens}
    y = anet_reshape_2d(ctx0, y, y->ne[0], n_seq_tokens * n_seqs);
    y = build_lora_mm(model.layers[il].shortconv.out_proj, y);
    cb(y, "model.layers.{}.conv.out_proj", il);

    return y;
}

anet_tensor * llm_build_lfm_base::build_lfm_shortconv(anet_tensor * cur,
                                                      int il) {
    const int64_t d_conv = hparams.n_shortconv_l_cache - 1;

    auto * bcx = build_lora_mm(model.layers[il].shortconv.in_proj, cur);
    cb(bcx, "model.layers.{}.conv.in_proj", il);

    const int64_t chunk_size = bcx->ne[0] / 3;
    auto * b = anet_view_2d(ctx0, bcx, chunk_size, bcx->ne[1], bcx->nb[1], 0 * chunk_size * anet_element_size(bcx));
    auto * c = anet_view_2d(ctx0, bcx, chunk_size, bcx->ne[1], bcx->nb[1], 1 * chunk_size * anet_element_size(bcx));
    auto * x = anet_view_2d(ctx0, bcx, chunk_size, bcx->ne[1], bcx->nb[1], 2 * chunk_size * anet_element_size(bcx));

    // causal from a zero state
    auto * bx = anet_cont(ctx0, anet_transpose(ctx0, anet_mul(ctx0, b, x)));
    bx = anet_pad_ext(ctx0, bx, d_conv, 0, 0, 0, 0, 0, 0, 0);

    auto * conv_out = anet_ssm_conv(ctx0, bx, model.layers[il].shortconv.conv);
    cb(conv_out, "model.layers.{}.conv.conv", il);

    auto * y = anet_mul(ctx0, c, anet_reshape_2d(ctx0, conv_out, chunk_size, n_tokens));
    y = build_lora_mm(model.layers[il].shortconv.out_proj, y);
    cb(y, "model.layers.{}.conv.out_proj", il);

    return y;
}

anet_tensor * llm_build_lfm_base::build_lfm_dense_ffn(anet_tensor * cur,
                                                      int il) {
    ANET_ASSERT(!model.layers[il].ffn_up_b);
    ANET_ASSERT(!model.layers[il].ffn_gate_b);
    ANET_ASSERT(!model.layers[il].ffn_down_b);
    return build_ffn(cur,
        model.layers[il].ffn_up,   NULL,
        model.layers[il].ffn_gate, NULL,
        model.layers[il].ffn_down, NULL,
        NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
}

anet_tensor * llm_build_lfm_base::build_lfm_moe_ffn(anet_tensor * cur,
                                                    int il) {
    return build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            model.layers[il].ffn_exp_probs_b,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            static_cast<lm_expert_gating_func_type>(hparams.expert_gating_func),
            il);
}
