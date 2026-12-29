#include "models.h"

#include "lm-impl.h"

#include "lm-memory-recurrent.h"

void lm_model_raon1_mini::load_arch_hparams(lm_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,             hparams.ssm_d_conv);
    ml.get_key(LLM_KV_KDA_HEAD_DIM,                hparams.n_embd_head_kda);
    ml.get_key(LLM_KV_KDA_GATE_LOWER_BOUND,        hparams.kda_gate_lower_bound, false);

    uint32_t n_rda = 0;
    for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        n_rda += hparams.is_recr_impl[i];
        if (!hparams.is_recr_impl[i] && hparams.n_head_kv(i) != 1) {
            throw std::runtime_error(format("Raon-1 mini MLA layers must have one KV head, layer %u has %u", i, hparams.n_head_kv(i)));
        }
    }
    // the hybrid memory needs both kinds: RDA layers (head_count_kv 0) and MLA layers (head_count_kv 1)
    if (n_rda == 0 || n_rda == hparams.n_layer()) {
        throw std::runtime_error(format("Raon-1 mini needs both RDA and MLA layers, got %u RDA of %u layers", n_rda, hparams.n_layer()));
    }

    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,        hparams.n_expert_shared);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,  hparams.n_layer_dense_lead);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,       hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,        hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,         hparams.expert_gating_func);

    ml.get_key(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS, hparams.f_norm_rms_eps_latent);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,            hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,        hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,      hparams.dsv4_hc_eps);
    ml.get_key(LLM_KV_HYPER_CONNECTION_MAGNITUDE,    hparams.hc_magnitude);
    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,          hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA,   hparams.situ_linear_beta);

    // The Raon router normalizes selected scores by sum(scores) + 1e-20.
    hparams.expert_weights_norm_eps = 1e-20f;

    auto require = [](bool ok, const std::string & what) {
        if (!ok) {
            throw std::runtime_error("invalid Raon-1 mini hyperparameters: " + what);
        }
    };
    // accepted ranges; only 2-4 mHC streams and a conv width of 4 have been run (the released model uses 4 streams)
    require(hparams.dsv4_hc_mult >= 2 && hparams.dsv4_hc_mult <= 8, format("hyper_connection.count %u is not in [2, 8]", hparams.dsv4_hc_mult));
    require(hparams.ssm_d_conv == 4, format("ssm.conv_kernel %u is not 4", hparams.ssm_d_conv));
    require(hparams.ssm_dt_rank > 0, "ssm.time_step_rank is 0");
    require(hparams.n_lora_q > 0 && hparams.n_lora_kv > 0, "q_lora_rank or kv_lora_rank is 0");
    // the absorbed MLA attends over the latent: V is the kv_lora_rank-wide latent
    require(hparams.n_embd_head_v_full == hparams.n_lora_kv, format("the MLA value length %u is not kv_lora_rank %u", hparams.n_embd_head_v_full, hparams.n_lora_kv));
    require(hparams.n_embd_head_k_mla() > hparams.n_rot(), format("the MLA key length %u is not larger than the RoPE dimension %u", hparams.n_embd_head_k_mla(), hparams.n_rot()));
    require(hparams.f_norm_rms_eps_latent > 0 && hparams.dsv4_hc_eps > 0, "a normalization epsilon is not positive");
    require(hparams.hc_magnitude > 0, "hyper_connection.magnitude is not positive");
    require(hparams.situ_beta > 0 && hparams.situ_linear_beta > 0, "a SiTU beta is not positive");
    require(hparams.n_layer_dense_lead <= hparams.n_layer(), format("leading_dense_block_count %u is larger than block_count %u", hparams.n_layer_dense_lead, hparams.n_layer()));
    const auto head_dim = hparams.n_embd_head_kda;
    require(head_dim == 16 || head_dim == 32 || head_dim == 64 || head_dim == 128,
            format("RDA head dimension %u is not 16, 32, 64 or 128", head_dim));

    switch (hparams.n_layer()) {
        case 25: type = LLM_TYPE_29B_A4B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void lm_model_raon1_mini::load_arch_tensors(lm_model_loader &) {
    LM_LOAD_LOCALS;

    const int64_t hc = hparams.dsv4_hc_mult;
    // selector width per mHC site: pre (hc) + post (hc) + combination ((hc-1)^2, Helmert coordinates)
    const int64_t hc_mix_dim = 2*hc + (hc - 1)*(hc - 1);

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc*n_embd, hc_mix_dim}, 0);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
        // scale: alpha_pre, alpha_post, alpha_z, eta
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {4}, 0);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc*n_embd, hc_mix_dim}, 0);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {4}, 0);

        const int64_t head_dim = hparams.n_embd_head_kda;
        const int64_t d_conv   = hparams.ssm_d_conv;
        const int64_t d_inner  = head_dim * n_head;

        if (hparams.is_recr(i)) {
            layer.ssm_q_conv = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_Q, "weight", i), {d_conv, 1, d_inner, 1}, 0);
            layer.ssm_k_conv = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_K, "weight", i), {d_conv, 1, d_inner, 1}, 0);
            layer.ssm_v_conv = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_V, "weight", i), {d_conv, 1, d_inner, 1}, 0);

            create_tensor_qkv(layer, i, n_embd, d_inner, d_inner, d_inner, 0);

            layer.ssm_f_a  = create_tensor(tn(LLM_TENSOR_SSM_F_A,  "weight", i), {n_embd, hparams.ssm_dt_rank}, 0);
            layer.ssm_f_b  = create_tensor(tn(LLM_TENSOR_SSM_F_B,  "weight", i), {hparams.ssm_dt_rank, d_inner}, 0);
            layer.ssm_beta = create_tensor(tn(LLM_TENSOR_SSM_BETA, "weight", i), {n_embd, n_head}, 0);
            layer.ssm_rda  = create_tensor(tn(LLM_TENSOR_SSM_RDA,  "weight", i), {n_embd, n_head}, 0);

            layer.ssm_a = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, i), {n_head}, 0);
            layer.ssm_dt_b = create_tensor(tn(LLM_TENSOR_SSM_DT, "bias", i), {d_inner}, 0);

            layer.ssm_g      = create_tensor(tn(LLM_TENSOR_SSM_G,    "weight", i), {n_embd, d_inner}, 0);
            layer.ssm_o_norm = create_tensor(tn(LLM_TENSOR_SSM_NORM, "weight", i), {head_dim}, 0);
            layer.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {d_inner, n_embd}, 0);
        } else {
            const int64_t q_lora_rank      = hparams.n_lora_q;
            const int64_t kv_lora_rank     = hparams.n_lora_kv;
            const int64_t n_embd_head_k    = hparams.n_embd_head_k_mla();
            const int64_t n_embd_head_v    = hparams.n_embd_head_v_mla();
            const int64_t qk_rope_head_dim = hparams.n_rot();
            const int64_t qk_nope_head_dim = n_embd_head_k - qk_rope_head_dim;

            layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,  "weight", i), {q_lora_rank}, 0);
            layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), {kv_lora_rank}, 0);
            layer.wq_a = create_tensor(tn(LLM_TENSOR_ATTN_Q_A, "weight", i), {n_embd, q_lora_rank}, 0);
            layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q_B, "weight", i), {q_lora_rank, n_head*n_embd_head_k}, 0);
            layer.wkv_a_mqa = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", i), {n_embd, kv_lora_rank + qk_rope_head_dim}, 0);
            layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K_B, "weight", i), {qk_nope_head_dim, kv_lora_rank, n_head}, 0);
            layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V_B, "weight", i), {kv_lora_rank, n_embd_head_v, n_head}, 0);
            layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_head*n_embd_head_v}, 0);

            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_head * n_embd_head_v, n_embd}, 0);
        }

        if (i < (int) hparams.n_layer_dense_lead) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        } else {
            const int64_t n_ff_exp = hparams.n_ff_exp();

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);

            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);

            if (hparams.n_expert_shared > 0) {
                const int64_t n_ff_shexp = n_ff_exp * hparams.n_expert_shared;
                layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp}, 0);
                layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp, n_embd}, 0);
                layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp}, 0);
            }
        }
    }
}

std::unique_ptr<llm_graph_context> lm_model_raon1_mini::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// decay gate from x = f_b(f_a(cur)) + dt_bias; ssm_a holds -exp(A_log)
// with gate_lower_bound: g = lower_bound * sigmoid(exp(A_log) * x), else g = -softplus(exp(A_log) * x)
anet_tensor * lm_model_raon1_mini::graph::build_rda_gate(anet_tensor * x, anet_tensor * ssm_a) {
    const int64_t head_dim = hparams.n_embd_head_kda;

    anet_tensor * A = anet_reshape_3d(ctx0, ssm_a, 1, n_head, 1);

    x = anet_reshape_3d(ctx0, x, head_dim, n_head, n_tokens);
    x = anet_mul(ctx0, x, A);

    // gate_lower_bound is not a clamp - when set, it swaps the decay gate activation
    if (hparams.kda_gate_lower_bound > -INFINITY) {
        x = anet_sigmoid(ctx0, anet_scale(ctx0, x, -1.0f));
        return anet_scale(ctx0, x, hparams.kda_gate_lower_bound);
    }

    return anet_neg(ctx0, anet_softplus(ctx0, anet_neg(ctx0, x)));
}

// Raon delta attention: a gated delta-rule layer whose write gate differs from its erase gate
anet_tensor * lm_model_raon1_mini::graph::build_rda_layer(
        anet_tensor * cur, const lm_layer & layer, llm_graph_input_rs * inp_rs, int il) {
    const int64_t head_dim     = hparams.n_embd_head_kda;
    const int64_t d_conv       = hparams.ssm_d_conv;
    const int64_t d_inner      = head_dim * n_head;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    anet_tensor * conv_states_all = inp_rs->mctx->get_r_l(il);
    anet_tensor * conv_states_seq = build_rs(inp_rs, conv_states_all, conv_states_all->ne[0], n_seqs);

    anet_tensor * Qcur = build_kda_conv1d(inp_rs, conv_states_all, conv_states_seq, 0, build_lora_mm(layer.wq, cur),
            layer.ssm_q_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
    anet_tensor * Kcur = build_kda_conv1d(inp_rs, conv_states_all, conv_states_seq, 1, build_lora_mm(layer.wk, cur),
            layer.ssm_k_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
    anet_tensor * Vcur = build_kda_conv1d(inp_rs, conv_states_all, conv_states_seq, 2, build_lora_mm(layer.wv, cur),
            layer.ssm_v_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, il);
    cb(Qcur, "rda_q_conv", il);
    cb(Kcur, "rda_k_conv", il);
    cb(Vcur, "rda_v_conv", il);

    anet_tensor * f_a = build_lora_mm(layer.ssm_f_a, cur);
    anet_tensor * g1  = build_lora_mm(layer.ssm_f_b, f_a);
    g1 = anet_add(ctx0, g1, layer.ssm_dt_b);
    g1 = build_rda_gate(g1, layer.ssm_a);
    cb(g1, "rda_g1", il);

    g1 = anet_reshape_4d(ctx0, g1, head_dim, n_head, n_seq_tokens, n_seqs);

    // erase gate sigmoid(beta), write gate sigmoid(beta + delta); the write/erase ratio is folded into V
    anet_tensor * beta = build_lora_mm(layer.ssm_beta, cur);
    beta = anet_reshape_4d(ctx0, beta, 1, n_head, n_seq_tokens, n_seqs);
    anet_tensor * delta = build_lora_mm(layer.ssm_rda, cur);
    delta = anet_reshape_4d(ctx0, delta, 1, n_head, n_seq_tokens, n_seqs);
    anet_tensor * erase = anet_softplus(ctx0, anet_neg(ctx0, beta));
    anet_tensor * write = anet_softplus(ctx0, anet_neg(ctx0, anet_add(ctx0, beta, delta)));
    Vcur = anet_mul(ctx0, Vcur, anet_exp(ctx0, anet_sub(ctx0, erase, write)));
    cb(Vcur, "rda_v_scaled", il);
    beta = anet_sigmoid(ctx0, beta);
    cb(beta, "rda_beta", il);

    // same as HF F.normalize(eps=1e-6): x / max(||x||, eps)
    const float eps_norm = 1e-6f;
    Qcur = anet_l2_norm(ctx0, Qcur, eps_norm);
    Kcur = anet_l2_norm(ctx0, Kcur, eps_norm);

    anet_tensor * g2 = build_lora_mm(layer.ssm_g, cur);

    // scan and state update
    anet_tensor * ssm_states_all = inp_rs->mctx->get_s_l(il);
    anet_tensor * state = build_rs(inp_rs, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = anet_reshape_4d(ctx0, state, head_dim, head_dim, n_head, n_seqs);

    anet_tensor * output = build_recurrent_attn(inp_rs, ssm_states_all, Qcur, Kcur, Vcur, g1, beta, state, il);
    output = anet_cont(ctx0, output);
    cb(output, "rda_scan_out", il);

    // output gate, then RMSNorm(o) * sigmoid(g2)
    g2 = anet_reshape_3d(ctx0, g2, head_dim, n_head, n_tokens);

    anet_tensor * o      = anet_reshape_3d(ctx0, output, head_dim, n_head, n_tokens);
    anet_tensor * normed = build_norm(o, layer.ssm_o_norm, nullptr, LLM_NORM_RMS, il);
    cb(g2, "rda_g2", il);
    cb(normed, "rda_normed", il);
    anet_tensor * gated = anet_mul(ctx0, normed, anet_sigmoid(ctx0, g2));

    gated = anet_cont_2d(ctx0, gated, d_inner, n_tokens);
    cur   = build_lora_mm(layer.wo, gated);
    cb(cur, "rda_out", il);

    return cur;
}

anet_tensor * lm_model_raon1_mini::graph::build_hc_pre(
        anet_tensor * x, anet_tensor * fn, anet_tensor * scale, anet_tensor * base,
        anet_tensor ** post, anet_tensor ** comb, int il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nm = hc - 1;
    const int64_t nt = x->ne[2];
    anet_tensor * flat = anet_reshape_2d(ctx0, x, n_embd*hc, nt);
    anet_tensor * rms = anet_sqrt(ctx0, anet_scale_bias(ctx0, anet_mean(ctx0, anet_sqr(ctx0, flat)), 1.0f, hparams.dsv4_hc_eps));
    anet_tensor * mixes = anet_div(ctx0, build_lora_mm(fn, flat), rms);
    cb(mixes, "hc_mixes", il);

    auto affine = [&](int64_t offset, int64_t width, int64_t si) {
        anet_tensor * z = anet_view_2d(ctx0, mixes, width, nt, mixes->nb[1], offset*mixes->nb[0]);
        anet_tensor * a = anet_view_1d(ctx0, scale, 1, si*scale->nb[0]);
        anet_tensor * b = anet_view_1d(ctx0, base, width, offset*base->nb[0]);
        return anet_add(ctx0, anet_mul(ctx0, z, a), b);
    };
    anet_tensor * pre = anet_sigmoid(ctx0, affine(0, hc, 0));
    *post = anet_scale(ctx0, anet_sigmoid(ctx0, affine(hc, hc, 1)), hparams.hc_magnitude);
    // combination: z ((hc-1)^2 Helmert coordinates) -> e = H z H^T, rho = 1 + max(0, max(-e / chart_base)),
    // phi = chart_base + e / rho (doubly stochastic), comb = I + sigmoid(eta) * (phi - I)
    anet_tensor * z = anet_cont_3d(ctx0, affine(2*hc, nm*nm, 2), nm, nm, nt);
    anet_tensor * e = anet_mul_mat(ctx0, helmert, z);
    e = anet_mul_mat(ctx0, helmert, anet_cont(ctx0, anet_transpose(ctx0, e)));
    anet_tensor * ratio = anet_neg(ctx0, anet_div(ctx0, e, chart_base));
    ratio = anet_reshape_2d(ctx0, ratio, hc*hc, nt);
    anet_tensor * rho = anet_pool_1d(ctx0, ratio, ANET_OP_POOL_MAX, hc*hc, hc*hc, 0);
    rho = anet_scale_bias(ctx0, anet_clamp(ctx0, rho, 0.0f, INFINITY), 1.0f, 1.0f);
    rho = anet_reshape_3d(ctx0, rho, 1, 1, nt);
    anet_tensor * phi = anet_add(ctx0, anet_div(ctx0, e, rho), chart_base);
    anet_tensor * gamma = anet_sigmoid(ctx0, anet_view_1d(ctx0, scale, 1, 3*scale->nb[0]));
    *comb = anet_add(ctx0, anet_mul(ctx0, anet_sub(ctx0, phi, identity), gamma), identity);
    cb(*comb, "hc_comb", il);
    cb(pre, "hc_pre", il);
    cb(*post, "hc_post", il);

    if (cparams.fused_dsv4_hc_pre) {
        anet_tensor * result = anet_dsv4_hc_pre(ctx0, x, pre);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, result, il});
        return result;
    }

    anet_tensor * result = nullptr;
    for (int64_t i = 0; i < hc; ++i) {
        anet_tensor * xi = anet_view_2d(ctx0, x, n_embd, nt, x->nb[2], i*x->nb[1]);
        anet_tensor * wi = anet_view_2d(ctx0, pre, 1, nt, pre->nb[1], i*pre->nb[0]);
        anet_tensor * term = anet_mul(ctx0, xi, wi);
        result = result ? anet_add(ctx0, result, term) : term;
    }
    return result;
}

anet_tensor * lm_model_raon1_mini::graph::build_hc_post(
        anet_tensor * x, anet_tensor * branch, anet_tensor * post, anet_tensor * comb, int il) {
    if (cparams.fused_dsv4_hc_post) {
        anet_tensor * result = anet_dsv4_hc_post(ctx0, branch, x, post, comb);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, result, il});
        return result;
    }

    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    anet_tensor * result = nullptr;
    for (int64_t dst = 0; dst < hc; ++dst) {
        anet_tensor * sum = nullptr;
        for (int64_t src = 0; src < hc; ++src) {
            anet_tensor * xi = anet_view_2d(ctx0, x, n_embd, nt, x->nb[2], src*x->nb[1]);
            anet_tensor * wi = anet_view_2d(ctx0, comb, 1, nt, comb->nb[2], dst*comb->nb[0] + src*comb->nb[1]);
            anet_tensor * term = anet_mul(ctx0, xi, wi);
            sum = sum ? anet_add(ctx0, sum, term) : term;
        }
        anet_tensor * wi = anet_view_2d(ctx0, post, 1, nt, post->nb[1], dst*post->nb[0]);
        sum = anet_add(ctx0, sum, anet_mul(ctx0, branch, wi));
        sum = anet_reshape_3d(ctx0, sum, n_embd, 1, nt);
        result = result ? anet_concat(ctx0, result, sum, 1) : sum;
    }
    return result;
}

anet_tensor * lm_model_raon1_mini::graph::build_mla_layer(
        anet_tensor * cur, const lm_layer & layer, llm_graph_input_attn_k * inp_attn_k, int il) {
    const int64_t nr = hparams.n_rot();
    const int64_t nk = hparams.n_embd_head_k_mla();
    const int64_t nn = nk - nr;
    const int64_t rank = hparams.n_lora_kv;
    // Raon defines a separate RMSNorm epsilon for its Q and KV latent projections.
    const float eps = hparams.f_norm_rms_eps_latent;
    anet_tensor * q = build_lora_mm(layer.wq_a, cur);
    q = anet_mul(ctx0, anet_rms_norm(ctx0, q, eps), layer.attn_q_a_norm);
    cb(q, "mla_q_norm", il);
    q = build_lora_mm(layer.wq_b, q);
    anet_tensor * kv = build_lora_mm(layer.wkv_a_mqa, cur);
    anet_tensor * latent = anet_view_2d(ctx0, kv, rank, n_tokens, kv->nb[1], 0);
    latent = anet_mul(ctx0, anet_rms_norm(ctx0, latent, eps), layer.attn_kv_a_norm);
    cb(latent, "mla_kv_norm", il);
    // NoPE: the "rope" dims of q and k are concatenated as they are, without rotation
    anet_tensor * extra = anet_view_3d(ctx0, kv, nr, 1, n_tokens, kv->nb[1], kv->nb[1], rank*kv->nb[0]);
    anet_tensor * q_nope = anet_view_3d(ctx0, q, nn, n_head, n_tokens, nk*q->nb[0], q->nb[1], 0);
    anet_tensor * q_extra = anet_view_3d(ctx0, q, nr, n_head, n_tokens, nk*q->nb[0], q->nb[1], nn*q->nb[0]);
    q_nope = anet_permute(ctx0, q_nope, 0, 2, 1, 3);
    q_nope = build_lora_mm(layer.wk_b, q_nope);
    q_nope = anet_permute(ctx0, q_nope, 0, 2, 1, 3);
    q = anet_concat(ctx0, q_nope, q_extra, 0);
    latent = anet_reshape_3d(ctx0, latent, rank, 1, n_tokens);
    anet_tensor * k = anet_concat(ctx0, latent, extra, 0);
    anet_tensor * out = build_attn(inp_attn_k, nullptr, nullptr, q, k, latent,
            nullptr, nullptr, layer.wv_b, 1.0f/sqrtf(nk), il);
    out = anet_mul(ctx0, out, anet_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, cur)));
    cb(out, "mla_gated", il);
    return build_lora_mm(layer.wo, out);
}

// dense SiTU-GLU feed-forward for the lead layers and the shared expert:
//   situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
// build_ffn has no SiTU case; the routed experts go through build_moe_ffn, which has one
anet_tensor * lm_model_raon1_mini::graph::build_situ_ffn(
        anet_tensor * cur, anet_tensor * up, anet_tensor * gate, anet_tensor * down, int il) {
    const float beta = hparams.situ_beta;
    const float lb   = hparams.situ_linear_beta;

    anet_tensor * u = build_lora_mm(up, cur);
    cb(u, "ffn_up", il);
    anet_tensor * g = build_lora_mm(gate, cur);
    cb(g, "ffn_gate", il);

    anet_tensor * act = anet_scale(ctx0, anet_tanh(ctx0, anet_scale(ctx0, g, 1.0f/beta)), beta);
    act = anet_mul(ctx0, act, anet_sigmoid(ctx0, g));
    u   = anet_scale(ctx0, anet_tanh(ctx0, anet_scale(ctx0, u, 1.0f/lb)), lb);
    cur = anet_mul(ctx0, act, u);
    cb(cur, "ffn_situ", il);

    cur = build_lora_mm(down, cur);
    cb(cur, "ffn_out", il);
    return cur;
}

lm_model_raon1_mini::graph::graph(const llm_graph_params & params) : llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nm = hc - 1;
    helmert = nullptr;
    for (int64_t i = 0; i < hc; ++i) {
        anet_tensor * row = nullptr;
        for (int64_t j = 0; j < nm; ++j) {
            const float v = (i <= j ? 1.0f : i == j + 1 ? -(float) (j + 1) : 0.0f)/sqrtf((j + 1)*(j + 2));
            anet_tensor * c = anet_fill(ctx0, anet_new_tensor_1d(ctx0, ANET_TYPE_F32, 1), v);
            row = row ? anet_concat(ctx0, row, c, 0) : c;
        }
        row = anet_reshape_2d(ctx0, row, nm, 1);
        helmert = helmert ? anet_concat(ctx0, helmert, row, 1) : row;
    }
    identity = anet_diag(ctx0, anet_fill(ctx0, anet_new_tensor_1d(ctx0, ANET_TYPE_F32, hc), 1.0f));
    chart_base = anet_scale_bias(ctx0, identity, 0.5f, 0.5f/hc);

    anet_tensor * inp = build_inp_embd(model.tok_embd);
    inp = anet_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
    inp = anet_repeat_4d(ctx0, inp, n_embd, hc, n_tokens, 1);
    auto * inputs = build_inp_mem_hybrid_k();
    auto * inp_rs = inputs->get_recr();
    auto * inp_attn = inputs->get_attn();
    auto * out_ids = build_inp_out_ids();
    ANET_ASSERT(ubatch.n_seqs != 0 && ubatch.equal_seqs());
    ANET_ASSERT(ubatch.n_tokens == ubatch.n_seq_tokens*ubatch.n_seqs);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        anet_tensor * post;
        anet_tensor * comb;
        anet_tensor * cur = build_hc_pre(inp, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, &post, &comb, il);
        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);
        if (hparams.is_recr(il)) {
            cur = build_rda_layer(cur, layer, inp_rs, il);
        } else {
            cur = build_mla_layer(cur, layer, inp_attn, il);
        }
        inp = build_hc_post(inp, cur, post, comb, il);
        cb(inp, "hc_attn_out", il);
        cur = build_hc_pre(inp, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, &post, &comb, il);
        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);
        if (il < (int) hparams.n_layer_dense_lead) {
            cur = build_situ_ffn(cur, layer.ffn_up, layer.ffn_gate, layer.ffn_down, il);
        } else {
            anet_tensor * moe = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                hparams.n_expert, hparams.n_expert_used(),
                LLM_FFN_SITU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (lm_expert_gating_func_type) hparams.expert_gating_func,
                il);
            if (layer.ffn_gate_shexp) {
                anet_tensor * shared = build_situ_ffn(cur, layer.ffn_up_shexp, layer.ffn_gate_shexp,
                        layer.ffn_down_shexp, il);
                moe = anet_add(ctx0, moe, shared);
            }
            cur = moe;
        }
        inp = build_hc_post(inp, cur, post, comb, il);
        inp = build_cvec(inp, il);
        cb(inp, "l_out", il);
    }
    anet_tensor * cur = nullptr;
    for (int64_t i = 0; i < hc; ++i) {
        anet_tensor * x = anet_view_2d(ctx0, inp, n_embd, n_tokens, inp->nb[2], i*inp->nb[1]);
        cur = cur ? anet_add(ctx0, cur, x) : x;
    }
    cur = anet_scale(ctx0, cur, 1.0f/hc);
    if (out_ids) {
        cur = anet_get_rows(ctx0, cur, out_ids);
    }
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;
    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
