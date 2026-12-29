#include "models.h"

#include <cmath>

// linspace(1, 0) with sway sampling (coef 1), see UnifiedCFM.forward()
std::vector<float> mtmd_graph_voxcpm2_gen::t_span(int n_steps) {
    std::vector<float> t(n_steps + 1);
    for (int i = 0; i <= n_steps; i++) {
        const double x = 1.0 - (double) i / n_steps;
        t[i] = (float) (x + std::cos(M_PI / 2 * x) - 1.0 + x);
    }
    return t;
}

// SinusoidalPosEmb with scale 1000: [sin, cos], the frequency step divides by half - 1
std::vector<float> mtmd_graph_voxcpm2_gen::time_embd(int n_steps, int n_embd) {
    const std::vector<float> t = t_span(n_steps);
    const int half = n_embd / 2;
    std::vector<float> out((size_t) n_embd * n_steps);
    for (int s = 0; s < n_steps; s++) {
        for (int j = 0; j < half; j++) {
            const double a = 1000.0 * t[s] * std::exp(-std::log(10000.0) * j / (half - 1));
            out[(size_t) s * n_embd + j]        = (float) std::sin(a);
            out[(size_t) s * n_embd + half + j] = (float) std::cos(a);
        }
    }
    return out;
}

anet_tensor * mtmd_graph_voxcpm2_gen::inp_pos(const char * name, int n) const {
    anet_tensor * pos = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n);
    anet_set_name(pos, name);
    anet_set_input(pos);
    return pos;
}

anet_tensor * mtmd_graph_voxcpm2_gen::tfm(anet_tensor * x, const std::vector<mtmd_layer> & layers, anet_tensor * norm_w, anet_tensor * pos) const {
    const int64_t n_tok     = x->ne[1];
    const int64_t n_seq     = x->ne[2];
    const int     n_head    = hparams.n_head;
    const int     n_head_kv = hparams.n_head_kv;
    const float   kq_scale  = 1.0f / sqrtf((float) head_dim);
    anet_tensor * factors   = model.voxcpm2.rope_factors;

    for (size_t il = 0; il < layers.size(); il++) {
        const auto & layer = layers[il];
        anet_tensor * cur = build_norm(x, layer.ln_1_w, nullptr, NORM_TYPE_RMS, hparams.eps, (int) il);

        anet_tensor * q = anet_reshape_4d(ctx0, build_mm(layer.q_w, cur), head_dim, n_head,    n_tok, n_seq);
        anet_tensor * k = anet_reshape_4d(ctx0, build_mm(layer.k_w, cur), head_dim, n_head_kv, n_tok, n_seq);
        anet_tensor * v = anet_reshape_4d(ctx0, build_mm(layer.v_w, cur), head_dim, n_head_kv, n_tok, n_seq);
        q = anet_rope_ext(ctx0, q, pos, factors, head_dim, ANET_ROPE_TYPE_NEOX, rope_n_ctx_orig, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = anet_rope_ext(ctx0, k, pos, factors, head_dim, ANET_ROPE_TYPE_NEOX, rope_n_ctx_orig, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        cur = build_attn(layer.o_w, nullptr, q, k, v, nullptr, kq_scale, (int) il);
        x = anet_add(ctx0, x, anet_reshape_3d(ctx0, cur, cur->ne[0], n_tok, n_seq));

        cur = build_norm(x, layer.ln_2_w, nullptr, NORM_TYPE_RMS, hparams.eps, (int) il);
        cur = build_ffn(cur, layer.ff_up_w, nullptr, layer.ff_gate_w, nullptr, layer.ff_down_w, nullptr, FFN_SILU, (int) il);
        x = anet_add(ctx0, x, cur);
    }
    return build_norm(x, norm_w, nullptr, NORM_TYPE_RMS, hparams.eps, -1);
}

// each patch gets the special token in front, its output is the summary of the patch
anet_tensor * mtmd_graph_voxcpm2_gen::loc_enc(anet_tensor * latents, int n) const {
    const auto &  m      = model.voxcpm2;
    const int64_t n_embd = hparams.n_embd;

    anet_tensor * x = anet_add(ctx0, build_mm(m.enc_in_w, latents), m.enc_in_b);
    x = anet_reshape_3d(ctx0, x, n_embd, n_patch, n);
    anet_tensor * special = anet_repeat(ctx0, anet_reshape_3d(ctx0, m.enc_special, n_embd, 1, 1),
                                        anet_view_3d(ctx0, x, n_embd, 1, n, x->nb[1], x->nb[2], 0));
    x = anet_concat(ctx0, special, x, 1); // [n_embd, 1 + n_patch, n]
    x = tfm(x, m.enc_layers, m.enc_norm_w, inp_pos("inp_pos_enc", 1 + n_patch));
    x = anet_cont(ctx0, anet_view_2d(ctx0, x, n_embd, n, x->nb[2], 0));
    cb(x, "loc_enc_out", -1);
    return anet_add(ctx0, build_mm(m.enc_to_lm_w, x), m.enc_to_lm_b);
}

void mtmd_graph_voxcpm2_gen::build_res_inp() {
    const auto &  m      = model.voxcpm2;
    const int64_t n_text = m.fusion_b->ne[0];

    anet_tensor * h = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_text, n_rows);
    anet_set_name(h, "inp_raw");
    anet_set_input(h);
    anet_tensor * x = nullptr;
    if (audio_row) {
        x = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_text, n_rows);
        anet_set_name(x, "inp_feats");
        anet_set_input(x);
        // FSQ: tanh, then round to the grid of 1/9
        anet_tensor * q = anet_tanh(ctx0, anet_add(ctx0, build_mm(m.fsq_in_w, h), m.fsq_in_b));
        q = anet_scale(ctx0, anet_round(ctx0, anet_scale(ctx0, q, fsq_scale)), 1.0f / fsq_scale);
        h = anet_add(ctx0, build_mm(m.fsq_out_w, q), m.fsq_out_b);
    } else {
        x = anet_scale(ctx0, h, 0.0f); // a text row has no input row
    }

    // logit(stop) - logit(continue), only the row of the next frame needs it
    if (n_rows == 1) {
        anet_tensor * s = anet_silu(ctx0, anet_add(ctx0, build_mm(m.stop_proj_w, h), m.stop_proj_b));
        s = build_mm(m.stop_head_w, s);
        s = anet_sub(ctx0, anet_view_1d(ctx0, s, 1, anet_element_size(s)), anet_view_1d(ctx0, s, 1, 0));
        anet_set_name(s, "out_eos_score");
        anet_set_output(s);
        anet_build_forward_expand(gf, s);
    }

    // residual LM input rows, then the (FSQ'd) hidden states
    anet_tensor * r = anet_add(ctx0, build_mm(m.fusion_w, anet_concat(ctx0, h, x, 0)), m.fusion_b);
    anet_tensor * out = anet_concat(ctx0, r, h, 1);
    anet_set_name(out, "out_feats");
    anet_set_output(out);
    anet_build_forward_expand(gf, out);
}

// Euler solver from noise (t = 1) to the patch (t = 0), see UnifiedCFM.solve_euler()
void mtmd_graph_voxcpm2_gen::build_flow() {
    const auto &  m      = model.voxcpm2;
    const int64_t n_text = m.fusion_b->ne[0];
    const int64_t n_embd = hparams.n_embd;

    // FSQ'd hidden state, then the residual LM output
    anet_tensor * inp = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_text, 2);
    anet_set_name(inp, "inp_raw");
    anet_set_input(inp);
    anet_tensor * cond = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_latent, n_patch);
    anet_set_name(cond, "inp_cond");
    anet_set_input(cond);
    anet_tensor * noise = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_latent, n_patch);
    anet_set_name(noise, "inp_noise");
    anet_set_input(noise);
    anet_tensor * temb = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_embd, n_steps);
    anet_set_name(temb, "inp_temb");
    anet_set_input(temb);
    anet_tensor * pos = inp_pos("inp_pos_dit", n_dit_tok);

    anet_tensor * mu_lm  = anet_add(ctx0, build_mm(m.lm_to_dit_w,  anet_view_1d(ctx0, inp, n_text, 0)),          m.lm_to_dit_b);
    anet_tensor * mu_res = anet_add(ctx0, build_mm(m.res_to_dit_w, anet_view_1d(ctx0, inp, n_text, inp->nb[1])), m.res_to_dit_b);
    anet_tensor * mu   = anet_concat(ctx0, anet_reshape_2d(ctx0, mu_lm, n_embd, 1), anet_reshape_2d(ctx0, mu_res, n_embd, 1), 1);
    anet_tensor * mu_0 = anet_scale(ctx0, mu, 0.0f); // the unconditional branch has mu = 0

    temb = anet_silu(ctx0, anet_add(ctx0, build_mm(m.time0_w, temb), m.time0_b));
    temb = anet_add(ctx0, build_mm(m.time1_w, temb), m.time1_b);
    anet_tensor * cond_tok = anet_add(ctx0, build_mm(m.dit_cond_w, cond), m.dit_cond_b);

    const std::vector<float> t = t_span(n_steps);
    // CFG-Zero*: the first steps keep x as is
    const int n_zero = std::max(1, (int) ((n_steps + 1) * 0.04));

    anet_tensor * x = noise;
    for (int s = n_zero; s < n_steps; s++) {
        anet_tensor * t_tok = anet_view_2d(ctx0, temb, n_embd, 1, temb->nb[1], (size_t) s * temb->nb[1]);
        anet_tensor * x_tok = anet_add(ctx0, build_mm(m.dit_in_w, x), m.dit_in_b);
        anet_tensor * tail  = anet_concat(ctx0, anet_concat(ctx0, t_tok, cond_tok, 1), x_tok, 1);
        anet_tensor * h = anet_concat(ctx0,
            anet_reshape_3d(ctx0, anet_concat(ctx0, mu,   tail, 1), n_embd, n_dit_tok, 1),
            anet_reshape_3d(ctx0, anet_concat(ctx0, mu_0, tail, 1), n_embd, n_dit_tok, 1), 2);
        h = tfm(h, model.layers, model.post_ln_w, pos);
        h = anet_cont(ctx0, anet_view_3d(ctx0, h, n_embd, n_patch, 2, h->nb[1], h->nb[2], (size_t) (n_dit_tok - n_patch) * h->nb[1]));
        h = anet_add(ctx0, build_mm(m.dit_out_w, h), m.dit_out_b); // [n_latent, n_patch, 2]

        // guided velocity, the unconditional one is scaled by its projection on the conditional one
        anet_tensor * v_c = anet_view_2d(ctx0, h, n_latent, n_patch, h->nb[1], 0);
        anet_tensor * v_u = anet_view_2d(ctx0, h, n_latent, n_patch, h->nb[1], h->nb[2]);
        anet_tensor * st  = anet_div(ctx0, anet_sum(ctx0, anet_mul(ctx0, v_c, v_u)),
                                           anet_scale_bias(ctx0, anet_sum(ctx0, anet_sqr(ctx0, v_u)), 1.0f, 1e-8f));
        anet_tensor * v_s = anet_mul(ctx0, v_u, st);
        anet_tensor * v   = anet_add(ctx0, v_s, anet_scale(ctx0, anet_sub(ctx0, v_c, v_s), cfg_scale));
        x = anet_add(ctx0, x, anet_scale(ctx0, v, t[s + 1] - t[s]));
    }
    ANET_ASSERT(x != noise && "voxcpm2: not enough flow steps");
    anet_set_name(x, "out_feats");
    anet_set_output(x);
    anet_build_forward_expand(gf, x);

    // next backbone input row, the last node
    anet_build_forward_expand(gf, loc_enc(x, 1));
}

void mtmd_graph_voxcpm2_gen::build_latent_in() {
    anet_tensor * inp = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_latent, n_patch * n_rows);
    anet_set_name(inp, "inp_feats");
    anet_set_input(inp);
    anet_tensor * out = loc_enc(inp, n_rows);
    anet_set_name(out, "out_feats");
    anet_set_output(out);
    anet_build_forward_expand(gf, out);
}

std::vector<c2w_state_slot> list_voxcpm2_state_slots(const mtmd_hparams & /*hparams*/, const mtmd_model & model) {
    const auto & m = model.voxcpm2;
    std::vector<c2w_state_slot> slots;
    slots.push_back({"in_dw", m.dec_in_dw_w->ne[0] - 1, m.dec_in_dw_w->ne[2]});
    for (size_t ib = 0; ib < m.dec.size(); ib++) {
        const auto & blk = m.dec[ib];
        const std::string name = "up" + std::to_string(ib);
        slots.push_back({name, blk.conv_w->ne[0] / 2, blk.conv_w->ne[1]});
        for (size_t ir = 0; ir < blk.res.size(); ir++) {
            const auto & ru = blk.res[ir];
            slots.push_back({name + "_res" + std::to_string(ir),
                             (ru.conv1_w->ne[0] - 1) * mtmd_graph_voxcpm2_gen::res_dilations[ir], ru.conv1_w->ne[2]});
        }
    }
    slots.push_back({"out", m.dec_out_w->ne[0] - 1, m.dec_out_w->ne[1]});
    return slots;
}

// causal AudioVAE decoder, the conv states carry the left context between calls
void mtmd_graph_voxcpm2_gen::build_dec() {
    const auto & m = model.voxcpm2;

    anet_tensor * inp = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_latent, n_patch * n_rows);
    anet_set_name(inp, "inp_feats");
    anet_set_input(inp);

    mtmd_graph_qwen3tts_gen::code2wav dec(*this);
    for (const auto & slot : list_voxcpm2_state_slots(hparams, model)) {
        anet_tensor * t = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, slot.ne0, slot.ne1);
        anet_set_name(t, ("state_in_" + slot.name).c_str());
        anet_set_input(t);
        dec.state_in[slot.name] = t;
    }

    anet_tensor * x = anet_cont(ctx0, anet_transpose(ctx0, inp)); // [T, n_latent]
    x = dec.causal_conv1d_dw(x, m.dec_in_dw_w, m.dec_in_dw_b, "in_dw");
    x = dec.causal_conv1d(x, m.dec_in_w, m.dec_in_b, 1, "");
    for (size_t ib = 0; ib < m.dec.size(); ib++) {
        const auto & blk  = m.dec[ib];
        const std::string name = "up" + std::to_string(ib);
        const int64_t n_ch = m.dec_sr_scale[ib]->ne[0];

        // sample-rate conditioning, the row of the output rate is picked at conversion
        x = anet_add(ctx0, anet_mul(ctx0, x, anet_reshape_2d(ctx0, m.dec_sr_scale[ib], 1, n_ch)),
                           anet_reshape_2d(ctx0, m.dec_sr_bias[ib], 1, n_ch));
        x = dec.snake(x, blk.snake_alpha, blk.snake_beta);
        x = dec.causal_conv_transpose1d(x, blk.conv_w, blk.conv_b, (int) (blk.conv_w->ne[0] / 2), name);
        for (size_t ir = 0; ir < blk.res.size(); ir++) {
            const auto & ru = blk.res[ir];
            anet_tensor * h = dec.snake(x, ru.act1_alpha, ru.act1_beta);
            h = dec.causal_conv1d_dw(h, ru.conv1_w, ru.conv1_b, name + "_res" + std::to_string(ir), res_dilations[ir]);
            h = dec.snake(h, ru.act2_alpha, ru.act2_beta);
            h = dec.causal_conv1d(h, ru.conv2_w, ru.conv2_b, 1, "");
            x = anet_add(ctx0, x, h);
        }
        cb(x, "vae_block", (int) ib);
    }
    x = dec.snake(x, m.dec_post_alpha, m.dec_post_beta);
    x = dec.causal_conv1d(x, m.dec_out_w, m.dec_out_b, 1, "out");
    x = anet_tanh(ctx0, anet_reshape_1d(ctx0, x, x->ne[0]));
    anet_set_name(x, "out_audio");
    anet_set_output(x);
    anet_build_forward_expand(gf, x);

    for (auto & slot : dec.state_out) {
        anet_set_name(slot.second, ("state_out_" + slot.first).c_str());
        anet_set_output(slot.second);
        anet_build_forward_expand(gf, slot.second);
    }
}

anet_cgraph * mtmd_graph_voxcpm2_gen::build() {
    switch (gen_process) {
        case MTMD_SUBCTX_GEN_PROCESS_RES_INP:   build_res_inp();   break;
        case MTMD_SUBCTX_GEN_PROCESS_GEN_CODE:  build_flow();      break;
        case MTMD_SUBCTX_GEN_PROCESS_LATENT_IN: build_latent_in(); break;
        case MTMD_SUBCTX_GEN_PROCESS_GEN_WAV:   build_dec();       break;
        default: ANET_ABORT("voxcpm2: unknown gen_process");
    }
    return gf;
}
