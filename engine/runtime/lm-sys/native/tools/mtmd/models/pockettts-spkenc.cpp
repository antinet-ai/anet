#include "models.h"

// voice-prompt encoder: raw 24kHz waveform -> one conditioning row per 12.5Hz frame
// mimi encoder (SEANet + transformer + downsample), then flow_lm.speaker_proj_weight

// pre-norm block with layer scale on both residual paths, see mimi_transformer.py
anet_tensor * mtmd_graph_pockettts_spkenc::tfm_layer_forward(anet_tensor * cur, const mtmd_layer & layer, anet_tensor * inp_pos, anet_tensor * kq_mask, int il) const {
    const int64_t n_pos      = cur->ne[1];
    const int     tfm_d_head = (int) cur->ne[0] / tfm_n_head;

    anet_tensor * inp = cur;

    cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, tfm_eps, il);

    anet_tensor * Qcur = build_mm(layer.q_w, cur);
    anet_tensor * Kcur = build_mm(layer.k_w, cur);
    anet_tensor * Vcur = build_mm(layer.v_w, cur);

    Qcur = anet_reshape_3d(ctx0, Qcur, tfm_d_head, tfm_n_head, n_pos);
    Kcur = anet_reshape_3d(ctx0, Kcur, tfm_d_head, tfm_n_head, n_pos);
    Vcur = anet_reshape_3d(ctx0, Vcur, tfm_d_head, tfm_n_head, n_pos);

    Qcur = anet_rope_ext(ctx0, Qcur, inp_pos, nullptr, tfm_d_head, tfm_rope_type, 0,
                         tfm_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    Kcur = anet_rope_ext(ctx0, Kcur, inp_pos, nullptr, tfm_d_head, tfm_rope_type, 0,
                         tfm_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    cur = build_attn(layer.o_w, nullptr, Qcur, Kcur, Vcur, kq_mask, 1.0f / sqrtf((float) tfm_d_head), il);
    cur = anet_mul(ctx0, cur, layer.ls_1_w);
    cur = anet_add(ctx0, cur, inp);

    inp = cur;
    cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, tfm_eps, il);
    cur = build_ffn(cur, layer.ff_up_w, nullptr, nullptr, nullptr, layer.ff_down_w, nullptr, tfm_ffn_type, il);
    cur = anet_mul(ctx0, cur, layer.ls_2_w);
    cur = anet_add(ctx0, cur, inp);

    return cur;
}

anet_tensor * mtmd_graph_pockettts_spkenc::encode(const mtmd_graph_pockettts_seanet & seanet, anet_tensor * x, const std::vector<mtmd_layer> & layers) {
    anet_tensor * cur = seanet.encode(x);
    cb(cur, "mimi_enc", -1);

    // [T, 512] -> transformer works on [512, T]
    cur = anet_cont(ctx0, anet_transpose(ctx0, cur));

    anet_tensor * inp_pos = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, cur->ne[1]);
    anet_set_name(inp_pos, "inp_pos");
    anet_set_input(inp_pos);

    // the mimi transformer is causal with a sliding window, see _build_attention_mask()
    anet_tensor * kq_mask = build_inp_attn_mask(cur->ne[1], cur->ne[1]);

    for (size_t il = 0; il < layers.size(); il++) {
        cur = tfm_layer_forward(cur, layers[il], inp_pos, kq_mask, (int) il);
    }
    cb(cur, "mimi_enc_tfm", -1);

    // downsample to the model frame rate, [512, T] -> [T, 512] -> [T / mimi_downsample, C]
    cur = anet_cont(ctx0, anet_transpose(ctx0, cur));
    cur = seanet.conv1d(cur, model.downsample_w, nullptr, hparams.mimi_downsample, 1, true);
    cb(cur, "mimi_downsample", -1);

    return cur;
}

anet_cgraph * mtmd_graph_pockettts_spkenc::build() {
    // the preprocessor hands over the waveform as a single-row "mel", already [n_samples, 1]
    anet_tensor * inp_raw = build_inp_raw(1);
    anet_tensor * cur = anet_reshape_2d(ctx0, inp_raw, inp_raw->ne[0], inp_raw->ne[1]);

    mtmd_graph_pockettts_seanet seanet(*this);
    cur = encode(seanet, cur, model.layers);

    // voice latent -> backbone embd
    cur = anet_cont(ctx0, anet_transpose(ctx0, cur));
    cur = build_mm(model.spk_proj_w, cur);
    cb(cur, "spk_proj", -1);

    anet_build_forward_expand(gf, cur);
    return gf;
}
