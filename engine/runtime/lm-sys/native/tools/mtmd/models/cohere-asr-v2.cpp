#include "models.h"

#include <cmath>

// conv subsampling + macaron conformer with rope and qk norm, then a linear bridge to the decoder width
anet_cgraph * mtmd_graph_cohere_asr_v2::build() {
    const int   n_layer = hparams.n_layer;
    const int   n_embd  = hparams.n_embd;
    const int   n_head  = hparams.n_head;
    const int   d_head  = n_embd / n_head;
    const int   dw_pad  = (hparams.audio_conv_kernel_size - 1) / 2;
    const float eps     = hparams.eps;

    // [time, freq] -> [freq, time]
    anet_tensor * inp = build_inp_raw(1);
    anet_tensor * cur = anet_cont(ctx0, anet_transpose(ctx0, inp));

    // [freq, time, chan]
    cur = anet_conv_2d(ctx0, model.pre_encode_conv_X_w[0], cur, 2, 2, 1, 1, 1, 1);
    cur = anet_silu(ctx0, anet_add(ctx0, cur, model.pre_encode_conv_X_b[0]));
    for (int i : {2, 5}) {
        cur = anet_conv_2d_dw_direct(ctx0, model.pre_encode_conv_X_w[i], cur, 2, 2, 1, 1, 1, 1);
        cur = anet_add(ctx0, cur, model.pre_encode_conv_X_b[i]);
        cur = anet_conv_2d(ctx0, model.pre_encode_conv_X_w[i + 1], cur, 1, 1, 0, 0, 1, 1);
        cur = anet_silu(ctx0, anet_add(ctx0, cur, model.pre_encode_conv_X_b[i + 1]));
    }
    cb(cur, "pre_conv", -1);

    // [freq, time, chan] -> [freq * chan, time]
    cur = anet_cont(ctx0, anet_permute(ctx0, cur, 0, 2, 1, 3));
    cur = anet_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2]);
    cur = anet_add(ctx0, build_mm(model.pre_encode_out_w, cur), model.pre_encode_out_b);
    cb(cur, "pre_enc_out", -1);

    const int64_t n_pos = cur->ne[1];
    anet_tensor * pos = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos);
    anet_set_name(pos, "positions");
    anet_set_input(pos);

    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];

        // ffn 1, half step
        anet_tensor * x = build_norm(cur, layer.ff_norm_w, nullptr, NORM_TYPE_RMS, eps, il);
        x = build_ffn(x, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, layer.ff_gate_b, layer.ff_down_w, layer.ff_down_b, FFN_SILU, il);
        cur = anet_add(ctx0, cur, anet_scale(ctx0, x, 0.5f));
        cb(cur, "ffn1_out", il);

        // self attention, qk norm is applied before rope
        x = build_norm(cur, layer.ln_1_w, nullptr, NORM_TYPE_RMS, eps, il);
        anet_tensor * q = anet_reshape_3d(ctx0, build_mm(layer.q_w, x), d_head, n_head, n_pos);
        anet_tensor * k = anet_reshape_3d(ctx0, build_mm(layer.k_w, x), d_head, n_head, n_pos);
        anet_tensor * v = anet_reshape_3d(ctx0, build_mm(layer.v_w, x), d_head, n_head, n_pos);
        q = build_norm(q, layer.q_norm, nullptr, NORM_TYPE_RMS, eps, il);
        k = build_norm(k, layer.k_norm, nullptr, NORM_TYPE_RMS, eps, il);
        q = anet_rope_ext(ctx0, q, pos, nullptr, d_head, ANET_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = anet_rope_ext(ctx0, k, pos, nullptr, d_head, ANET_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        x = build_attn(layer.o_w, layer.o_b, q, k, v, nullptr, 1.0f / sqrtf((float) d_head), il);
        cur = anet_add(ctx0, cur, x);
        cb(cur, "attn_out", il);

        // conv module
        x = build_norm(cur, layer.norm_conv_w, nullptr, NORM_TYPE_RMS, eps, il);
        x = anet_add(ctx0, build_mm(layer.conv_pw1_w, x), layer.conv_pw1_b);
        {
            const int64_t d = x->ne[0] / 2;
            anet_tensor * val  = anet_view_2d(ctx0, x, d, x->ne[1], x->nb[1], 0);
            anet_tensor * gate = anet_view_2d(ctx0, x, d, x->ne[1], x->nb[1], d * x->nb[0]);
            x = anet_mul(ctx0, val, anet_sigmoid(ctx0, gate));
        }
        // use anet_ssm_conv for f32 precision
        x = anet_cont(ctx0, anet_transpose(ctx0, x));
        x = anet_pad_ext(ctx0, x, dw_pad, dw_pad, 0, 0, 0, 0, 0, 0);
        x = anet_ssm_conv(ctx0, x, layer.conv_dw_w);
        x = anet_add(ctx0, x, layer.conv_dw_b);
        // batch norm, folded into conv_norm at conversion
        x = anet_add(ctx0, anet_mul(ctx0, x, layer.conv_norm_w), layer.conv_norm_b);
        x = anet_silu(ctx0, x);
        x = anet_add(ctx0, build_mm(layer.conv_pw2_w, x), layer.conv_pw2_b);
        cur = anet_add(ctx0, cur, x);
        cb(cur, "conv_out", il);

        // ffn 2, half step
        x = build_norm(cur, layer.ff_norm_1_w, nullptr, NORM_TYPE_RMS, eps, il);
        x = build_ffn(x, layer.ff_up_1_w, layer.ff_up_1_b, layer.ff_gate_1_w, layer.ff_gate_1_b, layer.ff_down_1_w, layer.ff_down_1_b, FFN_SILU, il);
        cur = anet_add(ctx0, cur, anet_scale(ctx0, x, 0.5f));
        cb(cur, "layer_out", il);
    }

    cur = build_norm(cur, model.post_ln_w, nullptr, NORM_TYPE_RMS, eps, -1);
    cb(cur, "encoder_out", -1);

    cur = build_mm(model.mm_fc_w, cur);
    cb(cur, "projected", -1);

    anet_build_forward_expand(gf, cur);

    return gf;
}
