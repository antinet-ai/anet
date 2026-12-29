#include "models.h"

std::vector<c2w_state_slot> list_fish_rt_a_state_slots(const mtmd_hparams & hparams, const mtmd_model & model) {
    std::vector<c2w_state_slot> slots;

    const int64_t prefix = hparams.attn_window_size - 1;

    slots.push_back({"pos", 1, 1});
    for (size_t il = 0; il < model.layers.size(); il++) {
        slots.push_back({"k_" + std::to_string(il), model.layers[il].k_w->ne[1], prefix});
        slots.push_back({"v_" + std::to_string(il), model.layers[il].v_w->ne[1], prefix});
    }

    return slots;
}

// Fish Audio Realtime1 thinker: the Qwen3-Omni audio tower, with RoPE and a causal sliding window
// instead of the position embedding, see audio_encoder_fish_atd.py (fishaudio/realtime1-mini-atd)
// the conv stem works on 100-frame chunks, so only the attention window is carried between calls
anet_cgraph * mtmd_graph_fish_rt_a::build() {
    const int64_t prefix = hparams.attn_window_size - 1;

    anet_tensor * inp = build_inp_raw(1);
    const int64_t n_pos = qwen3a_tokens_for_frames(inp->ne[0]);

    std::map<std::string, anet_tensor *> state_in;
    std::vector<std::pair<std::string, anet_tensor *>> state_out;
    for (const auto & slot : list_fish_rt_a_state_slots(hparams, model)) {
        anet_tensor * t = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, slot.ne0, slot.ne1);
        anet_set_name(t, ("state_in_" + slot.name).c_str());
        anet_set_input(t);
        state_in[slot.name] = t;
    }

    anet_tensor * positions = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos);
    anet_set_name(positions, "positions");
    anet_set_input(positions);
    state_out.push_back({"pos", anet_scale_bias(ctx0, state_in.at("pos"), 1.0f, (float) n_pos)});

    // causal mask with a sliding window, shared by all layers
    anet_tensor * kq_mask = build_inp_attn_mask(prefix + n_pos, n_pos);

    inp = build_conv_stem(inp);

    // drop the outputs of the padding in the last chunk
    anet_tensor * inpL = anet_view_2d(ctx0, inp, inp->ne[0], n_pos, inp->nb[1], 0);

    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];

        anet_tensor * cur = build_norm(inpL, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, eps, il);

        anet_tensor * Qcur = anet_add(ctx0, build_mm(layer.q_w, cur), layer.q_b);
        anet_tensor * Kcur = anet_add(ctx0, build_mm(layer.k_w, cur), layer.k_b);
        anet_tensor * Vcur = anet_add(ctx0, build_mm(layer.v_w, cur), layer.v_b);

        Qcur = anet_reshape_3d(ctx0, Qcur, d_head, n_head,    n_pos);
        Kcur = anet_reshape_3d(ctx0, Kcur, d_head, n_head_kv, n_pos);

        Qcur = anet_rope_ext(ctx0, Qcur, positions, nullptr, d_head, ANET_ROPE_TYPE_NORMAL, 0, hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        Kcur = anet_rope_ext(ctx0, Kcur, positions, nullptr, d_head, ANET_ROPE_TYPE_NORMAL, 0, hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // the cached window goes in front, the tail is kept for the next call
        const std::string k_name = "k_" + std::to_string(il);
        const std::string v_name = "v_" + std::to_string(il);
        const int64_t n_embd_kv = d_head * n_head_kv;
        anet_tensor * K = anet_concat(ctx0, state_in.at(k_name), anet_reshape_2d(ctx0, Kcur, n_embd_kv, n_pos), 1);
        anet_tensor * V = anet_concat(ctx0, state_in.at(v_name), Vcur, 1);
        state_out.push_back({k_name, anet_cont(ctx0, anet_view_2d(ctx0, K, n_embd_kv, prefix, K->nb[1], (size_t) n_pos * K->nb[1]))});
        state_out.push_back({v_name, anet_cont(ctx0, anet_view_2d(ctx0, V, n_embd_kv, prefix, V->nb[1], (size_t) n_pos * V->nb[1]))});
        Kcur = anet_reshape_3d(ctx0, K, d_head, n_head_kv, prefix + n_pos);
        Vcur = anet_reshape_3d(ctx0, V, d_head, n_head_kv, prefix + n_pos);

        cur = build_attn(layer.o_w, layer.o_b, Qcur, Kcur, Vcur, kq_mask, kq_scale, il);
        cb(cur, "attn_out", il);

        cur  = anet_add(ctx0, cur, inpL);
        inpL = cur;

        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, eps, il);
        cur = build_ffn(cur,
            layer.ff_up_w, layer.ff_up_b,
            nullptr, nullptr,
            layer.ff_down_w, layer.ff_down_b,
            hparams.ffn_op, il);
        cb(cur, "ffn_out", il);

        inpL = anet_add(ctx0, inpL, cur);
        cb(inpL, "layer_out", il);
    }

    anet_tensor * cur = build_norm(inpL, model.post_ln_w, model.post_ln_b, NORM_TYPE_NORMAL, eps, -1);
    cb(cur, "after_transformer", -1);

    cur = build_projector(cur);

    // the state outputs go first so that the embeddings stay the last node of the graph
    for (const auto & s : state_out) {
        anet_set_name(s.second, ("state_out_" + s.first).c_str());
        anet_set_output(s.second);
        anet_build_forward_expand(gf, s.second);
    }

    anet_build_forward_expand(gf, cur);
    return gf;
}
