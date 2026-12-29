#include "models.h"

#include <cmath>

// pocket-tts generation stages
//
// GEN_CODE: backbone hidden state -> next 32-d latent (flow matching) + end-of-speech score
// GEN_WAV : a window of latents -> PCM, through the mimi decoder
//
// there is no codebook anywhere, "codes" in the mtmd API are continuous features here

anet_tensor * mtmd_graph_pockettts_gen::modulate(anet_tensor * x, anet_tensor * shift, anet_tensor * scale) const {
    anet_tensor * cur = anet_mul(ctx0, x, anet_scale_bias(ctx0, scale, 1.0f, 1.0f));
    return anet_add(ctx0, cur, shift);
}

// see TimestepEmbedder in the reference
anet_tensor * mtmd_graph_pockettts_gen::time_embed(const mtmd_flow_net::time_embd & te, float t) const {
    // t is a graph-build constant, so the cos/sin table can be folded into a scaled copy
    anet_tensor * args = anet_scale(ctx0, te.freqs, t);
    anet_tensor * emb  = anet_concat(ctx0, anet_cos(ctx0, args), anet_sin(ctx0, args), 0);

    anet_tensor * cur = build_mm(te.up_w, emb);
    cur = anet_add(ctx0, cur, te.up_b);
    cur = anet_silu(ctx0, cur);
    cur = build_mm(te.down_w, cur);
    cur = anet_add(ctx0, cur, te.down_b);

    if (hparams.flow_time_rms_norm) {
        cur = anet_rms_norm(ctx0, cur, 1e-5f);
        cur = anet_mul(ctx0, cur, te.norm);
    } else {
        // this "RMSNorm" divides by the unbiased variance, not the mean square
        // it also rescales the input, not the centered value, see _rms_norm() in mlp.py
        const int64_t n = cur->ne[0];
        anet_tensor * mean = anet_mean(ctx0, cur);
        anet_tensor * dev  = anet_sub(ctx0, cur, mean);
        anet_tensor * var  = anet_mean(ctx0, anet_sqr(ctx0, dev));
        var = anet_scale_bias(ctx0, var, (float) n / (float) (n - 1), 1e-5f);
        cur = anet_div(ctx0, cur, anet_sqrt(ctx0, var));
        cur = anet_mul(ctx0, cur, te.norm);
    }

    return cur;
}

// one velocity evaluation: v(cond, s, t, x)
anet_tensor * mtmd_graph_pockettts_gen::flow_forward(anet_tensor * cond, anet_tensor * x, float s, float t) const {
    const auto & flow = model.flow;

    anet_tensor * cur = build_mm(flow.input_proj_w, x);
    cur = anet_add(ctx0, cur, flow.input_proj_b);

    // the two time conditions are averaged, then added to the projected backbone state
    anet_tensor * ts = anet_add(ctx0, time_embed(flow.time[0], s), time_embed(flow.time[1], t));
    ts = anet_scale(ctx0, ts, 1.0f / (float) flow.time.size());

    anet_tensor * c = build_mm(flow.cond_embd_w, cond);
    c = anet_add(ctx0, c, flow.cond_embd_b);

    anet_tensor * y = anet_add(ctx0, ts, c);
    cb(y, "flow_cond", -1);

    const int64_t n_ch = flow.blocks.empty() ? 0 : flow.blocks[0].norm_w->ne[0];

    for (size_t il = 0; il < flow.blocks.size(); il++) {
        const auto & blk = flow.blocks[il];

        anet_tensor * mod = build_mm(blk.ada_w, anet_silu(ctx0, y));
        mod = anet_add(ctx0, mod, blk.ada_b);

        anet_tensor * shift = anet_view_1d(ctx0, mod, n_ch, 0);
        anet_tensor * scale = anet_view_1d(ctx0, mod, n_ch, (size_t) n_ch * mod->nb[0]);
        anet_tensor * gate  = anet_view_1d(ctx0, mod, n_ch, (size_t) 2 * n_ch * mod->nb[0]);

        anet_tensor * h = build_norm(cur, blk.norm_w, blk.norm_b, NORM_TYPE_NORMAL, 1e-6f, (int) il);
        h = modulate(h, shift, scale);
        h = build_mm(blk.up_w, h);
        h = anet_add(ctx0, h, blk.up_b);
        h = anet_silu(ctx0, h);
        h = build_mm(blk.down_w, h);
        h = anet_add(ctx0, h, blk.down_b);

        cur = anet_add(ctx0, cur, anet_mul(ctx0, gate, h));
        cb(cur, "flow_blk", (int) il);
    }

    // final layer: the norm has no weights, only the AdaLN modulation
    anet_tensor * mod = build_mm(flow.final_ada_w, anet_silu(ctx0, y));
    mod = anet_add(ctx0, mod, flow.final_ada_b);

    anet_tensor * shift = anet_view_1d(ctx0, mod, n_ch, 0);
    anet_tensor * scale = anet_view_1d(ctx0, mod, n_ch, (size_t) n_ch * mod->nb[0]);

    cur = build_norm(cur, nullptr, nullptr, NORM_TYPE_NORMAL, 1e-6f, -1);
    cur = modulate(cur, shift, scale);
    cur = build_mm(flow.final_proj_w, cur);
    cur = anet_add(ctx0, cur, flow.final_proj_b);

    return cur;
}

// state carried between GEN_WAV calls: rope offset, per-layer KV window, conv left context
// and the transposed-conv overlap tails
std::vector<c2w_state_slot> list_pockettts_state_slots(const mtmd_hparams & hparams, const mtmd_model & model) {
    std::vector<c2w_state_slot> slots;
    if (model.gen_upsample_w == nullptr) {
        return slots; // not a pocket-tts decoder
    }
    const auto & seanet = model.seanet;

    // the slots below are sized from these
    ANET_ASSERT(!model.gen_tfm_layers.empty());
    ANET_ASSERT((int) seanet.stages.size() >= hparams.seanet_n_stage);
    ANET_ASSERT((int) hparams.seanet_ratios.size() >= hparams.seanet_n_stage);
    ANET_ASSERT(hparams.mimi_tfm_context > 1 && hparams.mimi_downsample > 0);

    slots.push_back({"pos", 1, 1});

    const int64_t n_embd_a = model.gen_tfm_layers[0].q_w->ne[1];
    const int64_t prefix   = hparams.mimi_tfm_context - 1;
    for (size_t il = 0; il < model.gen_tfm_layers.size(); il++) {
        slots.push_back({"tfm_k_" + std::to_string(il), n_embd_a, prefix});
        slots.push_back({"tfm_v_" + std::to_string(il), n_embd_a, prefix});
    }

    // upsample is depthwise, its output channel count is the input one
    slots.push_back({"up", model.gen_upsample_w->ne[0] - hparams.mimi_downsample, model.gen_upsample_w->ne[2]});

    slots.push_back({"dec_in", seanet.conv_in_w->ne[0] - 1, seanet.conv_in_w->ne[1]});
    for (int i = 0; i < hparams.seanet_n_stage; i++) {
        const auto & stage  = seanet.stages[i];
        const int    stride = hparams.seanet_ratios[hparams.seanet_n_stage - 1 - i];
        slots.push_back({"dec_up_" + std::to_string(i), stage.scale_conv_w->ne[0] - stride, stage.scale_conv_w->ne[1]});
        slots.push_back({"dec_res_" + std::to_string(i), stage.res_conv1_w->ne[0] - 1, stage.res_conv1_w->ne[1]});
    }
    slots.push_back({"dec_out", seanet.conv_out_w->ne[0] - 1, seanet.conv_out_w->ne[1]});

    return slots;
}

anet_cgraph * mtmd_graph_pockettts_gen::build() {
    if (gen_process == MTMD_SUBCTX_GEN_PROCESS_GEN_CODE) {
        // the backbone hidden state arrives as the single batch entry
        anet_tensor * h_state = build_inp_raw(1);
        h_state = anet_reshape_2d(ctx0, h_state, n_mmproj_embd, 1);

        // end-of-speech probe, thresholded on the host side
        anet_tensor * eos = build_mm(model.gen_out_eos_w, h_state);
        eos = anet_add(ctx0, eos, model.gen_out_eos_b);
        anet_set_name(eos, "out_eos_score");
        anet_set_output(eos);
        anet_build_forward_expand(gf, eos);

        const int64_t n_latent = model.gen_input_lin_w->ne[0];

        anet_tensor * noise = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_latent, 1);
        anet_set_name(noise, "inp_noise");
        anet_set_input(noise);

        // lsd_decode: integrate the velocity field from the noise sample
        anet_tensor * cur = noise;
        for (int i = 0; i < n_step; i++) {
            const float s = (float) i / (float) n_step;
            const float t = (float) (i + 1) / (float) n_step;
            anet_tensor * v = flow_forward(h_state, cur, s, t);
            cur = anet_add(ctx0, cur, anet_scale(ctx0, v, 1.0f / (float) n_step));
        }
        cb(cur, "flow_latent", -1);

        anet_set_name(cur, "out_feats");
        anet_set_output(cur);
        anet_build_forward_expand(gf, cur);

        // the same latent, projected into the backbone's input space for the next step
        anet_tensor * embd = build_mm(model.gen_input_lin_w, cur);
        if (model.gen_input_lin_b) {
            embd = anet_add(ctx0, embd, model.gen_input_lin_b);
        }
        cb(embd, "gen_embd", -1);
        anet_build_forward_expand(gf, embd);

        return gf;
    }

    // GEN_WAV: [32, n_frames] latents -> PCM
    anet_tensor * feats = anet_new_tensor_2d(ctx0, ANET_TYPE_F32,
                                             model.gen_input_lin_w->ne[0], n_frames);
    anet_set_name(feats, "inp_feats");
    anet_set_input(feats);

    // denormalize, then the DummyQuantizer up-projection
    anet_tensor * cur = anet_add(ctx0, anet_mul(ctx0, feats, model.gen_emb_std), model.gen_emb_mean);
    cur = build_mm(model.gen_quant_out_w, cur);
    cb(cur, "quant_out", -1);

    mtmd_graph_pockettts_seanet seanet(*this);
    seanet.state_inputs(list_pockettts_state_slots(hparams, model));

    cur = seanet.mimi_decode(cur, n_head, eps);

    seanet.state_outputs(gf);

    // [n_samples, 1] -> [n_samples], clamped like the reference output
    cur = anet_reshape_1d(ctx0, cur, cur->ne[0]);
    cur = anet_clamp(ctx0, cur, -1.0f, 1.0f);
    anet_set_name(cur, "out_audio");
    anet_set_output(cur);
    anet_build_forward_expand(gf, cur);

    return gf;
}
