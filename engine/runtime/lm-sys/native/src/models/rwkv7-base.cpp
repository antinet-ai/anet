#include "models.h"

#include "lm-memory-recurrent.h"

llm_build_rwkv7_base::llm_build_rwkv7_base(const lm_model & model, const llm_graph_params & params) :
    llm_graph_context(params),
    model(model) {}

anet_tensor * llm_build_rwkv7_base::build_rwkv7_channel_mix(const lm_layer * layer,
                                                            anet_tensor *       cur,
                                                            anet_tensor *       x_prev,
                                                            llm_arch            arch) const {
    anet_tensor * sx = anet_sub(ctx0, x_prev, cur);
    switch (arch) {
        case LLM_ARCH_RWKV7:
            {
                anet_tensor * xk = anet_add(ctx0, anet_mul(ctx0, sx, layer->channel_mix_lerp_k), cur);

                anet_tensor * k = anet_sqr(ctx0, anet_relu(ctx0, build_lora_mm(layer->channel_mix_key, xk)));

                cur = build_lora_mm(layer->channel_mix_value, k);
            }
            break;
        default:
            ANET_ABORT("fatal error");
    }
    return cur;
}

anet_tensor * llm_build_rwkv7_base::build_rwkv7_time_mix(llm_graph_input_rs * inp,
                                                         anet_tensor *        cur,
                                                         anet_tensor *        x_prev,
                                                         anet_tensor *&       first_layer_value,
                                                         const lm_ubatch & ubatch,
                                                         int                  il) const {
    const auto * mctx_cur = static_cast<const lm_memory_recurrent_context *>(mctx);

    const auto n_tokens     = ubatch.n_tokens;
    const auto n_seqs       = ubatch.n_seqs;
    const auto n_embd       = hparams.n_embd;
    const auto head_size    = hparams.wkv_head_size;
    const auto head_count   = n_embd / head_size;
    const auto n_seq_tokens = ubatch.n_seq_tokens;

    const auto kv_head = mctx_cur->get_head();

    const auto & layer = model.layers[il];

    bool has_gating = layer.time_mix_g1 && layer.time_mix_g2;

    anet_tensor * sx    = anet_sub(ctx0, x_prev, cur);
    anet_tensor * dummy = anet_new_tensor_4d(ctx0, ANET_TYPE_F32, n_embd, n_seq_tokens, n_seqs, has_gating ? 6 : 5);
    sx                  = anet_repeat(ctx0, sx, dummy);

    anet_tensor * xxx = anet_add(ctx0, anet_mul(ctx0, sx, layer.time_mix_lerp_fused), cur);

    anet_tensor * xr = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], 0);
    anet_tensor * xw = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * sizeof(float));
    anet_tensor * xk = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 2 * sizeof(float));
    anet_tensor * xv = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 3 * sizeof(float));
    anet_tensor * xa = anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 4 * sizeof(float));
    anet_tensor * xg =
        has_gating ? anet_view_2d(ctx0, xxx, n_embd, n_tokens, xxx->nb[1], n_embd * n_tokens * 5 * sizeof(float)) :
                     nullptr;

    anet_tensor * r = build_lora_mm(layer.time_mix_receptance, xr);
    anet_tensor * w = anet_add(
        ctx0, anet_mul_mat(ctx0, layer.time_mix_w2, anet_tanh(ctx0, anet_mul_mat(ctx0, layer.time_mix_w1, xw))),
        layer.time_mix_w0);
    w = anet_exp(ctx0, anet_scale(ctx0, anet_sigmoid(ctx0, w), -0.606531));

    anet_tensor * k = build_lora_mm(layer.time_mix_key, xk);
    anet_tensor * v = build_lora_mm(layer.time_mix_value, xv);
    if (first_layer_value == nullptr) {
        first_layer_value = v;
    } else {
        // Add the first layer value as a residual connection.
        v = anet_add(ctx0, v,
                     anet_mul(ctx0, anet_sub(ctx0, first_layer_value, v),
                              anet_sigmoid(ctx0, anet_add(ctx0,
                                                          anet_mul_mat(ctx0, layer.time_mix_v2,
                                                                       anet_mul_mat(ctx0, layer.time_mix_v1, xv)),
                                                          layer.time_mix_v0))));
    }
    anet_tensor * g = nullptr;
    if (layer.time_mix_g1 && layer.time_mix_g2) {
        g = anet_mul_mat(ctx0, layer.time_mix_g2, anet_sigmoid(ctx0, anet_mul_mat(ctx0, layer.time_mix_g1, xg)));
    }
    anet_tensor * a = anet_sigmoid(
        ctx0, anet_add(ctx0, anet_mul_mat(ctx0, layer.time_mix_a2, anet_mul_mat(ctx0, layer.time_mix_a1, xa)),
                       layer.time_mix_a0));

    anet_tensor * kk = anet_reshape_3d(ctx0, anet_mul(ctx0, k, layer.time_mix_k_k), head_size, head_count, n_tokens);
    kk               = anet_l2_norm(ctx0, kk, 1e-12);

    anet_tensor * ka = anet_mul(ctx0, k, layer.time_mix_k_a);
    k                = anet_add(ctx0, k, anet_sub(ctx0, anet_mul(ctx0, a, ka), ka));

    r = anet_reshape_3d(ctx0, r, head_size, head_count, n_tokens);
    w = anet_reshape_3d(ctx0, w, head_size, head_count, n_tokens);
    k = anet_reshape_3d(ctx0, k, head_size, head_count, n_tokens);
    v = anet_reshape_3d(ctx0, v, head_size, head_count, n_tokens);
    a = anet_reshape_3d(ctx0, a, head_size, head_count, n_tokens);

    anet_tensor * wkv_state = build_rs(inp, mctx_cur->get_s_l(il), hparams.n_embd_s(), n_seqs);

    anet_tensor * wkv_output = anet_rwkv_wkv7(ctx0, r, w, k, v, anet_neg(ctx0, kk), anet_mul(ctx0, kk, a), wkv_state);
    cur                      = anet_view_1d(ctx0, wkv_output, n_embd * n_tokens, 0);
    wkv_state = anet_view_1d(ctx0, wkv_output, n_embd * head_size * n_seqs, n_embd * n_tokens * sizeof(float));

    anet_build_forward_expand(
        gf, anet_cpy(ctx0, wkv_state,
                     anet_view_1d(ctx0, mctx_cur->get_s_l(il), hparams.n_embd_s() * n_seqs,
                                  hparams.n_embd_s() * kv_head * anet_element_size(mctx_cur->get_s_l(il)))));

    if (layer.time_mix_ln && layer.time_mix_ln_b) {
        // group norm with head_count groups
        cur = anet_reshape_3d(ctx0, cur, n_embd / head_count, head_count, n_tokens);
        cur = anet_norm(ctx0, cur, 64e-5f);

        // Convert back to regular vectors.
        cur = anet_reshape_2d(ctx0, cur, n_embd, n_tokens);
        cur = anet_add(ctx0, anet_mul(ctx0, cur, layer.time_mix_ln), layer.time_mix_ln_b);
    } else {
        cur = anet_reshape_2d(ctx0, cur, n_embd, n_tokens);
    }
    anet_tensor * rk = anet_sum_rows(
        ctx0, anet_mul(ctx0, anet_mul(ctx0, k, r), anet_reshape_2d(ctx0, layer.time_mix_r_k, head_size, head_count)));
    cur = anet_add(ctx0, cur, anet_reshape_2d(ctx0, anet_mul(ctx0, v, rk), n_embd, n_tokens));

    if (has_gating) {
        cur = anet_mul(ctx0, cur, g);
    }
    cur = build_lora_mm(layer.time_mix_output, cur);

    return anet_reshape_3d(ctx0, cur, n_embd, n_seq_tokens, n_seqs);
}
