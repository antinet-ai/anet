#include "models.h"

#include "lm-memory-recurrent.h"

llm_build_rwkv6_base::llm_build_rwkv6_base(const lm_model & model, const llm_graph_params & params) :
    llm_graph_context(params),
    model(model) {}

anet_tensor * llm_build_rwkv6_base::build_rwkv6_channel_mix(const lm_layer * layer,
                                                            anet_tensor *       cur,
                                                            anet_tensor *       x_prev,
                                                            llm_arch            arch) const {
    anet_tensor * sx = anet_sub(ctx0, x_prev, cur);
    switch (arch) {
        case LLM_ARCH_RWKV6:
            {
                anet_tensor * xk = anet_add(ctx0, anet_mul(ctx0, sx, layer->channel_mix_lerp_k), cur);
                anet_tensor * xr = anet_add(ctx0, anet_mul(ctx0, sx, layer->channel_mix_lerp_r), cur);

                anet_tensor * r = anet_sigmoid(ctx0, build_lora_mm(layer->channel_mix_receptance, xr));
                anet_tensor * k = anet_sqr(ctx0, anet_relu(ctx0, build_lora_mm(layer->channel_mix_key, xk)));
                cur             = anet_mul(ctx0, r, build_lora_mm(layer->channel_mix_value, k));
            }
            break;
        default:
            ANET_ABORT("fatal error");
    }
    return cur;
}

anet_tensor * llm_build_rwkv6_base::build_rwkv6_time_mix(llm_graph_input_rs * inp,
                                                         anet_tensor *        cur,
                                                         anet_tensor *        x_prev,
                                                         const lm_ubatch & ubatch,
                                                         int                  il) const {
    const auto * mctx_cur = static_cast<const lm_memory_recurrent_context *>(mctx);

    const auto n_tokens     = ubatch.n_tokens;
    const auto n_seqs       = ubatch.n_seqs;
    const auto n_seq_tokens = ubatch.n_seq_tokens;
    const auto n_embd       = hparams.n_embd;
    const auto head_size    = hparams.wkv_head_size;
    const auto n_head       = n_embd / head_size;
    const auto n_head_kv    = hparams.n_head_kv(il);

    const auto kv_head = mctx_cur->get_head();

    const auto & layer = model.layers[il];

    bool is_qrwkv = layer.time_mix_first == nullptr;

    anet_tensor * sx = anet_sub(ctx0, x_prev, cur);

    sx  = anet_reshape_2d(ctx0, sx, n_embd, n_tokens);
    cur = anet_reshape_2d(ctx0, cur, n_embd, n_tokens);

    anet_tensor * xxx = anet_add(ctx0, anet_mul(ctx0, sx, layer.time_mix_lerp_x), cur);

    xxx = anet_reshape_4d(ctx0, anet_tanh(ctx0, anet_mul_mat(ctx0, layer.time_mix_w1, xxx)),
                          layer.time_mix_w1->ne[1] / 5, 1, 5, n_tokens);

    xxx = anet_cont(ctx0, anet_permute(ctx0, xxx, 0, 1, 3, 2));

    xxx = anet_mul_mat(
        ctx0, anet_reshape_4d(ctx0, layer.time_mix_w2, layer.time_mix_w2->ne[0], layer.time_mix_w2->ne[1], 1, 5), xxx);

    anet_tensor *xw, *xk, *xv, *xr, *xg;
    if (layer.time_mix_lerp_fused) {
        // fusing these weights makes some performance improvement
        sx  = anet_reshape_3d(ctx0, sx, n_embd, 1, n_tokens);
        cur = anet_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
        xxx = anet_add(ctx0, anet_mul(ctx0, anet_add(ctx0, xxx, layer.time_mix_lerp_fused), sx), cur);
        xw  = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], 0);
        xk  = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * sizeof(float));
        xv  = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 2 * sizeof(float));
        xr  = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 3 * sizeof(float));
        xg  = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 4 * sizeof(float));
    } else {
        // for backward compatibility
        xw = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], 0);
        xk = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * sizeof(float));
        xv = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 2 * sizeof(float));
        xr = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 3 * sizeof(float));
        xg = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 4 * sizeof(float));

        xw = anet_add(ctx0, anet_mul(ctx0, anet_add(ctx0, xw, layer.time_mix_lerp_w), sx), cur);
        xk = anet_add(ctx0, anet_mul(ctx0, anet_add(ctx0, xk, layer.time_mix_lerp_k), sx), cur);
        xv = anet_add(ctx0, anet_mul(ctx0, anet_add(ctx0, xv, layer.time_mix_lerp_v), sx), cur);
        xr = anet_add(ctx0, anet_mul(ctx0, anet_add(ctx0, xr, layer.time_mix_lerp_r), sx), cur);
        xg = anet_add(ctx0, anet_mul(ctx0, anet_add(ctx0, xg, layer.time_mix_lerp_g), sx), cur);
    }
    anet_tensor * r = build_lora_mm(layer.time_mix_receptance, xr);
    anet_tensor * k = build_lora_mm(layer.time_mix_key, xk);
    anet_tensor * v = build_lora_mm(layer.time_mix_value, xv);
    if (layer.time_mix_receptance_b) {
        r = anet_add(ctx0, r, layer.time_mix_receptance_b);
    }
    if (layer.time_mix_key_b) {
        k = anet_add(ctx0, k, layer.time_mix_key_b);
    }
    if (layer.time_mix_value_b) {
        v = anet_add(ctx0, v, layer.time_mix_value_b);
    }
    anet_tensor * g = build_lora_mm(layer.time_mix_gate, xg);
    if (is_qrwkv) {
        g = anet_sigmoid(ctx0, g);
    } else {
        g = anet_silu(ctx0, g);
    }
    if (n_head_kv != 0 && n_head_kv != n_head) {
        ANET_ASSERT(n_head % n_head_kv == 0);
        k                 = anet_reshape_4d(ctx0, k, head_size, 1, n_head_kv, n_tokens);
        v                 = anet_reshape_4d(ctx0, v, head_size, 1, n_head_kv, n_tokens);
        anet_tensor * tmp = anet_new_tensor_4d(ctx0, ANET_TYPE_F32, head_size, n_head / n_head_kv, n_head_kv, n_tokens);
        k                 = anet_repeat(ctx0, k, tmp);
        v                 = anet_repeat(ctx0, v, tmp);
    }
    k = anet_reshape_3d(ctx0, k, head_size, n_head, n_tokens);
    v = anet_reshape_3d(ctx0, v, head_size, n_head, n_tokens);
    r = anet_reshape_3d(ctx0, r, head_size, n_head, n_tokens);

    anet_tensor * w =
        anet_mul_mat(ctx0, layer.time_mix_decay_w2, anet_tanh(ctx0, anet_mul_mat(ctx0, layer.time_mix_decay_w1, xw)));

    w = anet_add(ctx0, w, layer.time_mix_decay);
    w = anet_exp(ctx0, anet_neg(ctx0, anet_exp(ctx0, w)));
    w = anet_reshape_3d(ctx0, w, head_size, n_head, n_tokens);

    if (is_qrwkv) {
        // k = k * (1 - w)
        k = anet_sub(ctx0, k, anet_mul(ctx0, k, w));
    }
    anet_tensor * wkv_state = build_rs(inp, mctx_cur->get_s_l(il), hparams.n_embd_s(), n_seqs);

    anet_tensor * wkv_output;
    if (is_qrwkv) {
        wkv_output = anet_gated_linear_attn(ctx0, k, v, r, w, wkv_state, pow(head_size, -0.5f));
    } else {
        wkv_output = anet_rwkv_wkv6(ctx0, k, v, r, layer.time_mix_first, w, wkv_state);
    }
    cur       = anet_view_1d(ctx0, wkv_output, n_embd * n_tokens, 0);
    wkv_state = anet_view_1d(ctx0, wkv_output, n_embd * head_size * n_seqs, n_embd * n_tokens * sizeof(float));

    anet_build_forward_expand(
        gf, anet_cpy(ctx0, wkv_state,
                     anet_view_1d(ctx0, mctx_cur->get_s_l(il), hparams.n_embd_s() * n_seqs,
                                  hparams.n_embd_s() * kv_head * anet_element_size(mctx_cur->get_s_l(il)))));

    if (!is_qrwkv) {
        // group norm with head_count groups
        cur = anet_reshape_3d(ctx0, cur, n_embd / n_head, n_head, n_tokens);
        cur = anet_norm(ctx0, cur, 64e-5f);

        // Convert back to regular vectors.
        cur = anet_reshape_2d(ctx0, cur, n_embd, n_tokens);
        cur = anet_add(ctx0, anet_mul(ctx0, cur, layer.time_mix_ln), layer.time_mix_ln_b);
    } else {
        cur = anet_reshape_2d(ctx0, cur, n_embd, n_tokens);
    }
    cur = anet_mul(ctx0, cur, g);
    cur = build_lora_mm(layer.time_mix_output, cur);

    return anet_reshape_3d(ctx0, cur, n_embd, n_seq_tokens, n_seqs);
}
