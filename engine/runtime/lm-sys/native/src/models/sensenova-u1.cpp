#include "models.h"

namespace {
class llm_graph_input_pos_sensenova_u1 : public llm_graph_input_pos {
public:
    llm_graph_input_pos_sensenova_u1() : llm_graph_input_pos(4) {}

    void set_input(const lm_ubatch * ubatch) override {
        if (ubatch->pos && pos) {
            const int64_t n_tokens = ubatch->n_tokens;

            // U1 expects text-token positions in the temporal plane only: [t, 0, 0, 0].
            // The generic M-RoPE input uses [t, t, t, 0], so U1 needs a custom input class.
            if (ubatch->token) {
                std::vector<lm_pos> pos_data(n_tokens*n_pos_per_embd, 0);
                for (int i = 0; i < n_tokens; ++i) {
                    pos_data[i] = ubatch->pos[i];
                }
                anet_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*anet_element_size(pos));
            } else {
                anet_backend_tensor_set(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*anet_element_size(pos));
            }
        }
    }
};
}

void lm_model_sensenova_u1::load_arch_hparams(lm_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SPATIAL, rope_freq_base_spatial);
    if (hparams.n_embd_head_k() % 4 != 0 || hparams.n_embd_head_v() != hparams.n_embd_head_k()) {
        throw std::runtime_error("SenseNova U1 requires equal Q/K/V head sizes divisible by four");
    }
    switch (hparams.n_layer()) {
        case 42: type = LLM_TYPE_8B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void lm_model_sensenova_u1::load_arch_tensors(lm_model_loader &) {
    LM_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
    }
}

std::unique_ptr<llm_graph_context> lm_model_sensenova_u1::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

lm_model_sensenova_u1::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & model = static_cast<const lm_model_sensenova_u1 &>(this->model);

    const int64_t n_embd_head = hparams.n_embd_head_v();

    ANET_ASSERT(n_embd_head == hparams.n_embd_head_k());

    anet_tensor * cur;
    anet_tensor * inpL;

    auto normalize = [&](anet_tensor * x, anet_tensor * weight) {
        x = anet_rms_norm(ctx0, x, hparams.f_norm_rms_eps);

        return anet_mul(ctx0, x, weight);
    };

    inpL = build_inp_embd(model.tok_embd);

    anet_tensor * pos[3]{};
    auto inp = std::make_unique<llm_graph_input_pos_sensenova_u1>();
    auto & inp_pos = inp->pos;
    inp_pos = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    anet_set_input(inp_pos);
    res->add_input(std::move(inp));

    for (int axis = 0; axis < 3; ++axis) {
        pos[axis] = anet_view_1d(ctx0, inp_pos, n_tokens, axis*n_tokens*sizeof(int32_t));
    }

    auto normalize_and_rotate = [&](anet_tensor * x, anet_tensor * weight) {
        const int64_t heads = x->ne[1];
        x = anet_reshape_4d(ctx0, x, n_embd_head/2, 2, heads, n_tokens);
        x = normalize(x, anet_reshape_2d(ctx0, weight, n_embd_head/2, 2));
        x = anet_reshape_3d(ctx0, x, n_embd_head, heads, n_tokens);

        // Normalize temporal and spatial halves separately; rotate time, height, then width.
        for (int axis = 0; axis < 3; ++axis) {
            const int dims = axis == 0 ? n_embd_head/2 : n_embd_head/4;
            const int offset = axis == 0 ? 0 : n_embd_head/2 + (axis - 1)*n_embd_head/4;
            const float base = axis == 0 ? freq_base : model.rope_freq_base_spatial;
            x = anet_rope_ext(ctx0, x, pos[axis], nullptr, dims, ANET_ROPE_TYPE_NEOX,
                    n_ctx_orig, base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            anet_rope_set_offset(x, offset);
        }
        return x;
    };

    auto * inp_attn = build_attn_inp_kv();

    anet_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        anet_tensor * inpSA = inpL;

        // norm
        cur = normalize(inpL, model.layers[il].attn_norm);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = normalize_and_rotate(Qcur, model.layers[il].attn_q_norm);
            Kcur = normalize_and_rotate(Kcur, model.layers[il].attn_k_norm);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = anet_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = anet_get_rows(ctx0, inpSA, inp_out_ids);
        }
        anet_tensor * ffn_inp = anet_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // feed-forward network
        cur = normalize(ffn_inp, model.layers[il].ffn_norm);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = anet_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = normalize(cur, model.output_norm);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
