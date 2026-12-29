#include "models.h"

#include <cmath>
#include <map>
#include <string>

// tower RoPE: interleaved, first 64 dims of each head
static constexpr int   DRAMA3_N_ROT      = 64;
static constexpr float DRAMA3_ROPE_THETA = 1e7f;

std::vector<c2w_state_slot> list_drama3_state_slots(const mtmd_hparams & hparams, const mtmd_model & model) {
    std::vector<c2w_state_slot> slots;
    slots.push_back({"tower_pos", 1, 1, true});
    for (size_t il = 0; il < model.layers.size(); il++) {
        const int64_t n_kv = model.layers[il].k_w->ne[1];
        slots.push_back({"tower_k_" + std::to_string(il), n_kv, mtmd_graph_drama3_gen::n_pos_max, true});
        slots.push_back({"tower_v_" + std::to_string(il), n_kv, mtmd_graph_drama3_gen::n_pos_max, true});
    }
    for (auto & slot : list_c2w_state_slots(hparams, model)) {
        slots.push_back(slot);
    }
    return slots;
}

// h_out = out_norm(Block(eh_proj([enorm(mask * E[code] + extra); hnorm(h_in)])))
anet_tensor * mtmd_graph_drama3_gen::tower_layer(anet_tensor * x, int il, anet_tensor * code, anet_tensor * mask, anet_tensor * extra,
                                                 anet_tensor * inp_pos, anet_tensor * kq_mask, anet_tensor * k_slot, anet_tensor * v_slot, int pos) {
    const auto & layer = model.layers[il];
    const auto & tl    = model.drama3_layers[il];
    const int     n_head    = hparams.n_head;
    const int     n_head_kv = hparams.n_head_kv;
    const int64_t d_head    = layer.q_w->ne[1] / n_head;
    const int64_t n_kv      = d_head * n_head_kv;
    const float   eps       = hparams.eps;
    const int64_t n_rows    = kq_mask->ne[0];

    anet_tensor * e = anet_mul(ctx0, anet_get_rows(ctx0, tl.embd_w, code), mask);
    if (extra) {
        e = anet_add(ctx0, e, extra);
    }
    e = anet_mul(ctx0, anet_rms_norm(ctx0, e, eps), tl.enorm_w);
    anet_tensor * h = anet_mul(ctx0, anet_rms_norm(ctx0, x, eps), tl.hnorm_w);
    anet_tensor * mixed = anet_mul_mat(ctx0, tl.eh_proj_w, anet_concat(ctx0, e, h, 0));

    anet_tensor * cur = anet_mul(ctx0, anet_rms_norm(ctx0, mixed, eps), layer.ln_1_w);
    anet_tensor * q    = anet_reshape_3d(ctx0, anet_mul_mat(ctx0, layer.q_w, cur), d_head, n_head, 1);
    anet_tensor * k    = anet_reshape_3d(ctx0, anet_mul_mat(ctx0, layer.k_w, cur), d_head, n_head_kv, 1);
    anet_tensor * v    = anet_mul_mat(ctx0, layer.v_w, cur);
    anet_tensor * gate = anet_mul_mat(ctx0, layer.attn_gate_w, cur);

    q = anet_mul(ctx0, anet_rms_norm(ctx0, q, eps), layer.q_norm);
    k = anet_mul(ctx0, anet_rms_norm(ctx0, k, eps), layer.k_norm);
    q = anet_rope_ext(ctx0, q, inp_pos, nullptr, DRAMA3_N_ROT, ANET_ROPE_TYPE_NORMAL, 0, DRAMA3_ROPE_THETA, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = anet_rope_ext(ctx0, k, inp_pos, nullptr, DRAMA3_N_ROT, ANET_ROPE_TYPE_NORMAL, 0, DRAMA3_ROPE_THETA, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    // write K/V of this row to the slot, the mask hides the rows after pos
    anet_tensor * k_new = anet_reshape_2d(ctx0, k, n_kv, 1);
    anet_build_forward_expand(gf, anet_cpy(ctx0, k_new, anet_view_2d(ctx0, k_slot, n_kv, 1, k_slot->nb[1], (size_t) pos * k_slot->nb[1])));
    anet_build_forward_expand(gf, anet_cpy(ctx0, v,     anet_view_2d(ctx0, v_slot, n_kv, 1, v_slot->nb[1], (size_t) pos * v_slot->nb[1])));

    anet_tensor * attn = build_attn(nullptr, nullptr,
                                    anet_reshape_4d(ctx0, q,      d_head, n_head,    1,         1),
                                    anet_view_4d(ctx0, k_slot, d_head, n_head_kv, n_rows, 1, d_head * k_slot->nb[0], k_slot->nb[1], n_rows * k_slot->nb[1], 0),
                                    anet_view_4d(ctx0, v_slot, d_head, n_head_kv, n_rows, 1, d_head * v_slot->nb[0], v_slot->nb[1], n_rows * v_slot->nb[1], 0),
                                    kq_mask, 1.0f / sqrtf((float) d_head), il);
    attn = anet_mul(ctx0, attn, anet_sigmoid(ctx0, gate));
    cur = anet_add(ctx0, mixed, anet_mul_mat(ctx0, layer.o_w, attn));

    anet_tensor * ff = anet_mul(ctx0, anet_rms_norm(ctx0, cur, eps), layer.ln_2_w);
    ff = anet_swiglu_split(ctx0, anet_mul_mat(ctx0, layer.ff_gate_w, ff), anet_mul_mat(ctx0, layer.ff_up_w, ff));
    cur = anet_add(ctx0, cur, anet_mul_mat(ctx0, layer.ff_down_w, ff));

    cur = anet_mul(ctx0, anet_rms_norm(ctx0, cur, eps), tl.out_norm_w);
    cb(cur, "tower_out", il);
    return cur;
}

// one row: backbone hidden + next main code -> other codes of that frame + next backbone input
anet_cgraph * mtmd_graph_drama3_gen::build_tower() {
    const int     n_layer   = (int) model.layers.size();
    const int     n_heads   = (int) model.gen_code_head_w->ne[2]; // one per residual codebook
    const int     n_shared  = n_layer - n_heads;
    const int64_t n_cb      = model.gen_code_embd_w->ne[2];
    const int64_t n_embd_cb = model.gen_code_embd_w->ne[0];

    int pos = 0;
    std::vector<anet_tensor *> slots;
    const auto slot_list = list_drama3_state_slots(hparams, model);
    if (gen_state) {
        float pos_f = 0.0f;
        anet_backend_tensor_get(gen_state->slots[0], &pos_f, 0, sizeof(float));
        pos = (int) pos_f;
        slots = gen_state->slots;
    } else {
        // buffer reserve: no gen state, use stand-in slots, one per shape as the data is not read
        std::map<std::pair<int64_t, int64_t>, anet_tensor *> stand_in;
        for (const auto & slot : slot_list) {
            anet_tensor * t = nullptr;
            if (slot.in_place) {
                anet_tensor *& s = stand_in[{slot.ne0, slot.ne1}];
                if (!s) {
                    s = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, slot.ne0, slot.ne1);
                    anet_set_input(s);
                }
                t = s;
            }
            slots.push_back(t);
        }
    }
    ANET_ASSERT(pos < n_pos_max);

    anet_tensor * h = anet_new_tensor_1d(ctx0, ANET_TYPE_F32, n_mmproj_embd);
    anet_set_name(h, "inp_raw");
    anet_set_input(h);

    anet_tensor * inp_code0 = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, 1);
    anet_set_name(inp_code0, "inp_code0");
    anet_set_input(inp_code0);

    // codes 2.. of the input frame, as row ids of the merged codebook table
    anet_tensor * inp_extra = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_cb - 2);
    anet_set_name(inp_extra, "inp_extra");
    anet_set_input(inp_extra);

    // [next frame is speech, input frame is speech]
    anet_tensor * inp_scale = anet_new_tensor_1d(ctx0, ANET_TYPE_F32, 2);
    anet_set_name(inp_scale, "inp_scale");
    anet_set_input(inp_scale);

    anet_tensor * inp_pos = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, 1);
    anet_set_name(inp_pos, "inp_pos");
    anet_set_input(inp_pos);

    anet_tensor * kq_mask = build_inp_attn_mask(n_kv_read(gen_state ? pos : -1), 1);

    // teacher forcing (reference rows of a voice clone): codes 1.. of the frame are given, nothing is sampled
    const bool forced = n_frames == 2;
    anet_tensor * inp_rand  = nullptr;
    anet_tensor * inp_force = nullptr;
    if (forced) {
        inp_force = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_heads);
        anet_set_name(inp_force, "inp_force");
        anet_set_input(inp_force);
    } else {
        inp_rand = anet_new_tensor_1d(ctx0, ANET_TYPE_F32, n_heads);
        anet_set_name(inp_rand, "inp_rand");
        anet_set_input(inp_rand);
    }

    anet_tensor * mask     = anet_view_1d(ctx0, inp_scale, 1, 0);
    anet_tensor * extra_on = anet_view_1d(ctx0, inp_scale, 1, sizeof(float));

    anet_tensor * cb_all = anet_reshape_2d(ctx0, model.gen_code_embd_w, n_embd_cb, model.gen_code_embd_w->ne[1] * n_cb);
    anet_tensor * extra  = anet_cont(ctx0, anet_transpose(ctx0, anet_get_rows(ctx0, cb_all, inp_extra)));
    extra = anet_mul(ctx0, anet_reshape_2d(ctx0, anet_sum_rows(ctx0, extra), n_embd_cb, 1), extra_on);

    mtmd_graph_qwen3tts_gen::code_gen cg(*this, top_k, top_p);
    anet_tensor * out_codes = cg.cache_set(anet_new_tensor_2d(ctx0, ANET_TYPE_I32, 1, n_cb), 0, inp_code0);

    anet_tensor * code = inp_code0;
    anet_tensor * x    = anet_reshape_2d(ctx0, h, n_mmproj_embd, 1);
    for (int il = 0; il < n_layer; il++) {
        x = tower_layer(x, il, code, mask, il == 0 ? extra : nullptr, inp_pos, kq_mask, slots[1 + 2 * il], slots[2 + 2 * il], pos);
        if (il < n_shared) {
            continue;
        }
        const int ih = il - n_shared;
        if (forced) {
            code = anet_view_1d(ctx0, inp_force, 1, (size_t) ih * sizeof(int32_t));
            out_codes = cg.cache_set(out_codes, ih + 1, code);
            continue;
        }
        anet_tensor * head   = anet_view_2d(ctx0, model.gen_code_head_w, model.gen_code_head_w->ne[0], model.gen_code_head_w->ne[1],
                                            model.gen_code_head_w->nb[1], (size_t) ih * model.gen_code_head_w->nb[2]);
        anet_tensor * logits = anet_mul_mat(ctx0, head, x);
        if (temp > 0.0f && temp != 1.0f) {
            logits = anet_scale(ctx0, logits, 1.0f / temp);
        }
        code = cg.do_sampling(logits, anet_view_1d(ctx0, inp_rand, 1, (size_t) ih * sizeof(float)));
        out_codes = cg.cache_set(out_codes, ih + 1, code);
    }

    anet_tensor * pos_slot = slots[0];
    anet_build_forward_expand(gf, anet_cpy(ctx0, anet_scale_bias(ctx0, pos_slot, 1.0f, 1.0f), pos_slot));

    out_codes = anet_cont(ctx0, out_codes);
    anet_set_name(out_codes, "out_codes");
    anet_set_output(out_codes);
    anet_build_forward_expand(gf, out_codes);

    // backbone input of the next row: (E_lm[main] + E_cb1[code 1]) / sqrt(2)
    anet_tensor * code1 = anet_view_1d(ctx0, out_codes, 1, out_codes->nb[1]);
    anet_tensor * cb1   = anet_view_2d(ctx0, model.gen_code_embd_w, n_embd_cb, model.gen_code_embd_w->ne[1],
                                       model.gen_code_embd_w->nb[1], model.gen_code_embd_w->nb[2]);
    anet_tensor * out_embd = anet_add(ctx0, anet_get_rows(ctx0, model.gen_code_out_embd_w, inp_code0), anet_get_rows(ctx0, cb1, code1));
    out_embd = anet_scale(ctx0, out_embd, 1.0f / sqrtf(2.0f));
    cb(out_embd, "gen_audio_out", -1);
    anet_build_forward_expand(gf, out_embd);

    return gf;
}

// frames -> PCM, qwen3tts code2wav blocks without pre_conv and tfm projections
anet_cgraph * mtmd_graph_drama3_gen::build_codec() {
    const auto & c2w = model.c2w;
    const int64_t n_cb = model.gen_code_embd_w->ne[2];

    anet_tensor * inp_codes = anet_new_tensor_2d(ctx0, ANET_TYPE_I32, n_frames, n_cb);
    anet_set_name(inp_codes, "inp_codes");
    anet_set_input(inp_codes);

    mtmd_graph_qwen3tts_gen::code2wav dec(*this);
    dec.gelu_erf = true;
    for (const auto & slot : list_c2w_state_slots(hparams, model)) {
        anet_tensor * t = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, slot.ne0, slot.ne1);
        anet_set_name(t, ("state_in_" + slot.name).c_str());
        anet_set_input(t);
        dec.state_in[slot.name] = t;
    }

    // out_proj is folded into the codebook tables at conversion
    auto group_ids = [&](int g) {
        return anet_view_1d(ctx0, inp_codes, n_frames, (size_t) g * inp_codes->nb[1]);
    };
    anet_tensor * cur = anet_get_rows(ctx0, c2w.quant_first_cb_w, group_ids(0)); // [dim, T]
    for (int g = 1; g < n_cb; g++) {
        anet_tensor * table = anet_view_2d(ctx0, c2w.quant_rest_cb_w, c2w.quant_rest_cb_w->ne[0], c2w.quant_rest_cb_w->ne[1],
                                           c2w.quant_rest_cb_w->nb[1], (size_t) (g - 1) * c2w.quant_rest_cb_w->nb[2]);
        cur = anet_add(ctx0, cur, anet_get_rows(ctx0, table, group_ids(g)));
    }

    for (int il = 0; il < hparams.wav_tfm_n_layer; il++) {
        cur = dec.tfm_layer_forward(cur, c2w.tfm_layers[il], il);
    }
    cur = anet_mul(ctx0, anet_rms_norm(ctx0, cur, hparams.wav_tfm_eps), c2w.tfm_output_norm_w);
    cb(cur, "wav_tfm_out", -1);

    anet_tensor * x = anet_cont(ctx0, anet_transpose(ctx0, cur)); // [T, dim]
    for (size_t il = 0; il < c2w.upsample.size(); il++) {
        const auto & up = c2w.upsample[il];
        x = dec.causal_conv_transpose1d(x, up.conv_w, up.conv_b, 2, "");
        x = dec.convnext_block(x, up, "up" + std::to_string(il));
    }

    static constexpr int DAC_DILATIONS[3] = { 1, 3, 9 };
    x = dec.causal_conv1d(x, c2w.dac_entry_w, c2w.dac_entry_b, 1, "dac_entry");
    for (size_t il = 0; il < c2w.dac.size(); il++) {
        const auto & blk = c2w.dac[il];
        const int stride = (int) (blk.conv_w->ne[0] / 2);
        const std::string blk_name = "dac" + std::to_string(il);
        x = dec.snake(x, blk.snake_alpha, blk.snake_beta);
        x = dec.causal_conv_transpose1d(x, blk.conv_w, blk.conv_b, stride, blk_name + "_tail");
        for (size_t ir = 0; ir < blk.res.size(); ir++) {
            x = dec.dac_res_unit(x, blk.res[ir], DAC_DILATIONS[ir], blk_name + "_res" + std::to_string(ir));
        }
    }
    x = dec.snake(x, c2w.dac_post_snake_alpha, c2w.dac_post_snake_beta);
    x = dec.causal_conv1d(x, c2w.dac_post_conv_w, c2w.dac_post_conv_b, 1, "dac_post_conv");
    x = anet_tanh(ctx0, anet_reshape_1d(ctx0, x, x->ne[0]));
    anet_set_name(x, "out_audio");
    anet_set_output(x);
    anet_build_forward_expand(gf, x);

    for (auto & slot : dec.state_out) {
        anet_set_name(slot.second, ("state_out_" + slot.first).c_str());
        anet_set_output(slot.second);
        anet_build_forward_expand(gf, slot.second);
    }
    return gf;
}

anet_cgraph * mtmd_graph_drama3_gen::build() {
    return gen_process == MTMD_SUBCTX_GEN_PROCESS_GEN_WAV ? build_codec() : build_tower();
}
