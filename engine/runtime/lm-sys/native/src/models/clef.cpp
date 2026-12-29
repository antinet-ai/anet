#include "models.h"

#include "lm-ext.h"

#include <algorithm>
#include <cmath>

void lm_clef_head::load_hparams(lm_model_loader & ml, lm_hparams & hparams) {
    ml.get_key(LLM_KV_DECISION_ROUTING_BLOCK_COUNT, n_layer_routing);
    ml.get_key(LLM_KV_DECISION_BLOCK_COUNT,         n_layer_joint);
    ml.get_key(LLM_KV_DECISION_HEAD_COUNT,          n_head_decision);

    if (n_head_decision == 0 || n_layer_routing > LM_MAX_LAYERS || n_layer_joint > LM_MAX_LAYERS) {
        throw std::runtime_error("invalid size of the decision head");
    }

    // used by the head
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);

    // the output is one score per span, see lm_batch_ext_set_pool_span_type()
    hparams.n_embd_out_impl = 1;
}

void lm_model_clef::load_arch_hparams(lm_model_loader & ml) {
    lm_model_qwen35::load_arch_hparams(ml);
    head.load_hparams(ml, hparams);
}

void lm_clef_head::load_tensors(lm_model_loader & ml, lm_model_base & model) {
    const auto & tn = model.tn;
    const int64_t n_embd = model.hparams.n_embd;

    auto create_tensor = [&](const LLM_TN_IMPL & name, const std::initializer_list<int64_t> & ne, int flags) {
        return model.create_tensor(ml, name, ne, flags);
    };

    const auto * w_memory = ml.get_weight(tn(LLM_TENSOR_DECISION_PROJ_MEMORY, "weight").str().c_str());
    const auto * w_ffn    = ml.get_weight(tn(LLM_TENSOR_DEC_FFN_UP, "weight", 0).str().c_str());
    if (w_memory == nullptr || w_ffn == nullptr) {
        throw std::runtime_error("the decision head is missing");
    }
    const int64_t n_embd_h = w_memory->tensor->ne[1];
    const int64_t n_ff_h   = w_ffn->tensor->ne[1];

    if (n_embd_h % n_head_decision != 0) {
        throw std::runtime_error("invalid width of the decision head");
    }

    auto load_norm = [&](norm & n, llm_tensor type, int64_t size, int il = -1) {
        n.w = il < 0 ? create_tensor(tn(type, "weight"), {size}, 0) : create_tensor(tn(type, "weight", il), {size}, 0);
        n.b = il < 0 ? create_tensor(tn(type, "bias"),   {size}, 0) : create_tensor(tn(type, "bias",   il), {size}, 0);
    };

    auto load_attn = [&](attn & a, llm_tensor q, llm_tensor k, llm_tensor v, llm_tensor o, int il) {
        a.wq = create_tensor(tn(q, "weight", il), {n_embd_h, n_embd_h}, 0);
        a.bq = create_tensor(tn(q, "bias",   il), {n_embd_h}, 0);
        a.wk = create_tensor(tn(k, "weight", il), {n_embd_h, n_embd_h}, 0);
        a.bk = create_tensor(tn(k, "bias",   il), {n_embd_h}, 0);
        a.wv = create_tensor(tn(v, "weight", il), {n_embd_h, n_embd_h}, 0);
        a.bv = create_tensor(tn(v, "bias",   il), {n_embd_h}, 0);
        a.wo = create_tensor(tn(o, "weight", il), {n_embd_h, n_embd_h}, 0);
        a.bo = create_tensor(tn(o, "bias",   il), {n_embd_h}, 0);
    };

    head_layers.resize(n_layer_routing + n_layer_joint);
    for (int il = 0; il < (int) head_layers.size(); ++il) {
        auto & layer = head_layers[il];

        if (il < (int) n_layer_routing) {
            load_norm(layer.cross_norm_kv, LLM_TENSOR_DEC_CROSS_ATTN_NORM_KV, n_embd_h, il);
        } else {
            load_norm(layer.self_norm, LLM_TENSOR_DEC_ATTN_NORM, n_embd_h, il);
            load_attn(layer.self_attn, LLM_TENSOR_DEC_ATTN_Q, LLM_TENSOR_DEC_ATTN_K, LLM_TENSOR_DEC_ATTN_V, LLM_TENSOR_DEC_ATTN_OUT, il);
        }

        load_norm(layer.cross_norm, LLM_TENSOR_DEC_CROSS_ATTN_NORM, n_embd_h, il);
        load_attn(layer.cross_attn, LLM_TENSOR_DEC_CROSS_ATTN_Q, LLM_TENSOR_DEC_CROSS_ATTN_K, LLM_TENSOR_DEC_CROSS_ATTN_V, LLM_TENSOR_DEC_CROSS_ATTN_OUT, il);

        load_norm(layer.ffn_norm, LLM_TENSOR_DEC_FFN_NORM, n_embd_h, il);
        layer.ffn_up     = create_tensor(tn(LLM_TENSOR_DEC_FFN_UP,   "weight", il), {n_embd_h, n_ff_h}, 0);
        layer.ffn_up_b   = create_tensor(tn(LLM_TENSOR_DEC_FFN_UP,   "bias",   il), {n_ff_h}, 0);
        layer.ffn_down   = create_tensor(tn(LLM_TENSOR_DEC_FFN_DOWN, "weight", il), {n_ff_h, n_embd_h}, 0);
        layer.ffn_down_b = create_tensor(tn(LLM_TENSOR_DEC_FFN_DOWN, "bias",   il), {n_embd_h}, 0);
    }

    load_norm(hidden_norm,         LLM_TENSOR_DECISION_HIDDEN_NORM,         n_embd);
    load_norm(option_summary_norm, LLM_TENSOR_DECISION_OPTION_SUMMARY_NORM, n_embd_h);
    load_norm(field_norm,          LLM_TENSOR_DECISION_FIELD_NORM,          n_embd_h);
    load_norm(option_norm,         LLM_TENSOR_DECISION_OPTION_NORM,         n_embd_h);

    output_lexical = create_tensor(tn(LLM_TENSOR_OUTPUT_LEXICAL, "weight"), {n_embd, model.vocab.n_tokens()}, model.TENSOR_NOT_REQUIRED);

    if (output_lexical == nullptr) {
        output_lexical = model.tok_embd;
    }

    proj_memory          = create_tensor(tn(LLM_TENSOR_DECISION_PROJ_MEMORY,          "weight"), {n_embd, n_embd_h}, 0);
    proj_question        = create_tensor(tn(LLM_TENSOR_DECISION_PROJ_QUESTION,        "weight"), {n_embd, n_embd_h}, 0);
    proj_option_question = create_tensor(tn(LLM_TENSOR_DECISION_PROJ_OPTION_QUESTION, "weight"), {n_embd, n_embd_h}, 0);
    proj_global          = create_tensor(tn(LLM_TENSOR_DECISION_PROJ_GLOBAL,          "weight"), {n_embd, n_embd_h}, 0);
    proj_option_context  = create_tensor(tn(LLM_TENSOR_DECISION_PROJ_OPTION_CONTEXT,  "weight"), {n_embd, n_embd_h}, 0);
    proj_option_lexical  = create_tensor(tn(LLM_TENSOR_DECISION_PROJ_OPTION_LEXICAL,  "weight"), {n_embd, n_embd_h}, 0);

    scales    = create_tensor(tn(LLM_TENSOR_DECISION_SCALES),          {3}, 0);
    type_embd = create_tensor(tn(LLM_TENSOR_TOKEN_TYPES, "weight"),    {n_embd_h, 3}, 0);

    scorer       = create_tensor(tn(LLM_TENSOR_DECISION_SCORER,     "weight"), {4 * n_embd_h, n_embd_h}, 0);
    scorer_b     = create_tensor(tn(LLM_TENSOR_DECISION_SCORER,     "bias"),   {n_embd_h}, 0);
    scorer_out   = create_tensor(tn(LLM_TENSOR_DECISION_SCORER_OUT, "weight"), {n_embd_h, 1}, 0);
    scorer_out_b = create_tensor(tn(LLM_TENSOR_DECISION_SCORER_OUT, "bias"),   {1}, 0);
}

void lm_model_clef::load_arch_tensors(lm_model_loader & ml) {
    lm_model_qwen35::load_arch_tensors(ml);
    head.load_tensors(ml, *this);
}

std::unique_ptr<llm_graph_context> lm_model_clef::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// spans read by the head, [start, end) in ubatch token indices
struct clef_spans {
    struct question {
        int32_t type; // noul, choice, score
        int32_t start;
        int32_t end;
    };
    struct option {
        int32_t question;
        int32_t start;
        int32_t end;
    };
    std::vector<question> questions;
    std::vector<option>   options;
    std::vector<int32_t>  span_option; // option index of each span, -1 if not an option
    bool valid = false;
};

// see lm_batch_ext_set_pool_span_type()
// if no usable spans, return one empty question and one empty option
static clef_spans clef_get_spans(const lm_ubatch & ubatch) {
    clef_spans res;
    std::vector<bool> has_option;

    const auto spans = lm_ubatch_get_spans(ubatch);

    // TODO: support multiple sequences
    bool ok = !spans.empty() && ubatch.token != nullptr && ubatch.n_seqs_unq == 1;

    for (size_t i = 0; ok && i < spans.size(); i++) {
        const auto & span = spans[i];
        switch (span.type) {
            case LM_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL:
            case LM_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE:
            case LM_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE:
                res.questions.push_back({ span.type - LM_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL, span.start, span.end });
                res.span_option.push_back(-1);
                has_option.push_back(false);
                break;
            case LM_POOL_SPAN_TYPE_DECISION_OPTION:
                ok = !res.questions.empty();
                if (ok) {
                    res.span_option.push_back(res.options.size());
                    res.options.push_back({ (int32_t) res.questions.size() - 1, span.start, span.end });
                    has_option.back() = true;
                }
                break;
            default:
                ok = false;
        }
    }

    // the head reads the token ids of the spans, they cannot be embeddings
    for (int32_t i = 0; ok && ubatch.is_mixed() && i < (int32_t) ubatch.n_tokens; i++) {
        ok = !ubatch.type[i] || ubatch.span[i] == 0;
    }

    // each question needs an option
    res.valid = ok && !res.questions.empty() && std::find(has_option.begin(), has_option.end(), false) == has_option.end();
    if (!res.valid) {
        res.questions.clear();
        res.options.clear();
        res.questions.push_back({ 0, 0, 0 });
        res.options.push_back({ 0, 0, 0 });
        res.span_option.assign(spans.size(), -1);
    }
    return res;
}

// the head is sized for n_spans = min(n_tokens, LM_MAX_DECISION_SPANS), so its graph depends only on n_tokens
// n_spans counts questions and options, each question has an option, so there is always a spare question for the padding options
static size_t clef_n_questions(int64_t n_spans) { return n_spans / 2 + 1; }
static size_t clef_n_options  (int64_t n_spans) { return std::max<int64_t>(n_spans - 1, 1); }

// pooling matrices and indices computed from the spans
class lm_clef_head::input_decision : public llm_graph_input_i {
public:
    input_decision(const lm_ubatch & ubatch, uint32_t n_spans) :
        n_tokens(ubatch.n_tokens), n_questions(clef_n_questions(n_spans)), n_options(clef_n_options(n_spans)) {}

    void set_input(const lm_ubatch * ubatch) override {
        // a batch of embeddings has no token ids, and no usable spans
        const std::vector<lm_token> no_tokens(ubatch->token ? 0 : n_tokens, 0);
        anet_backend_tensor_set(tokens, ubatch->token ? ubatch->token : no_tokens.data(), 0, n_tokens * sizeof(lm_token));

        auto spans = clef_get_spans(*ubatch);
        const int32_t n_q_used = spans.questions.size();
        ANET_ASSERT((size_t) n_q_used < n_questions && spans.options.size() <= n_options);
        ANET_ASSERT(spans.span_option.size() <= (size_t) n_tokens);

        // the padding options belong to the first padding question, the questions do not read the padding questions
        spans.questions.resize(n_questions, { 0, 0, 0 });
        spans.options.resize(n_options, { n_q_used, 0, 0 });

        std::vector<float> q_mask(n_questions * n_questions, 0.0f);
        for (size_t i = 0; i < n_questions; i++) {
            std::fill(q_mask.begin() + i * n_questions + n_q_used, q_mask.begin() + (i + 1) * n_questions, -INFINITY);
        }
        anet_backend_tensor_set(question_mask, q_mask.data(), 0, anet_nbytes(question_mask));

        // scores are NaN if the spans cannot be used
        const float status_data = spans.valid || ubatch->span == nullptr ? 0.0f : NAN;
        anet_backend_tensor_set(status, &status_data, 0, anet_nbytes(status));

        // row n_options is 0, used by non-option and padding spans
        std::vector<int32_t> span_option_data(n_tokens, n_options);
        for (size_t i = 0; i < spans.span_option.size(); i++) {
            span_option_data[i] = spans.span_option[i] < 0 ? n_options : spans.span_option[i];
        }
        anet_backend_tensor_set(span_option, span_option_data.data(), 0, anet_nbytes(span_option));

        std::vector<float>   pool_q_data(n_tokens * n_questions, 0.0f);
        std::vector<int32_t> types(n_questions);
        for (size_t i = 0; i < n_questions; i++) {
            const auto & q = spans.questions[i];
            for (int32_t j = q.start; j < q.end; j++) {
                pool_q_data[i * n_tokens + j] = 1.0f / (q.end - q.start);
            }
            types[i] = q.type;
        }

        std::vector<float>   pool_o_data(n_tokens * n_options, 0.0f);
        std::vector<int32_t> owner(n_options);
        std::vector<float>   mask(n_options * n_questions, -INFINITY);
        for (size_t i = 0; i < n_options; i++) {
            const auto & o = spans.options[i];
            for (int32_t j = o.start; j < o.end; j++) {
                pool_o_data[i * n_tokens + j] = 1.0f / (o.end - o.start);
            }
            owner[i] = o.question;
            mask[o.question * n_options + i] = 0.0f;
        }
        // a padding question reads all options, a row of -inf gives NaN
        std::fill(mask.begin() + n_q_used * n_options, mask.end(), 0.0f);

        anet_backend_tensor_set(pool_q,          pool_q_data.data(), 0, anet_nbytes(pool_q));
        anet_backend_tensor_set(pool_o,          pool_o_data.data(), 0, anet_nbytes(pool_o));
        anet_backend_tensor_set(question_type,   types.data(),       0, anet_nbytes(question_type));
        anet_backend_tensor_set(option_question, owner.data(),       0, anet_nbytes(option_question));
        anet_backend_tensor_set(option_mask,     mask.data(),        0, anet_nbytes(option_mask));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // the values are computed again in set_input(), only the shapes must match
        return params.ubatch.n_tokens == (uint32_t) n_tokens;
    }

    anet_tensor * tokens          = nullptr; // I32 [n_tokens]
    anet_tensor * pool_q          = nullptr; // F32 [n_tokens, n_questions], mean over the span of the question
    anet_tensor * pool_o          = nullptr; // F32 [n_tokens, n_options], mean over the span of the option
    anet_tensor * question_type   = nullptr; // I32 [n_questions]
    anet_tensor * option_question = nullptr; // I32 [n_options]
    anet_tensor * option_mask     = nullptr; // F32 [n_options, n_questions], 0 if the option belongs to the question, else -inf
    anet_tensor * question_mask   = nullptr; // F32 [n_questions, n_questions], -inf for the padding questions
    anet_tensor * status          = nullptr; // F32 [1], added to the scores: 0, or NaN on invalid input
    anet_tensor * span_option     = nullptr; // I32 [n_tokens], n_tokens is the max number of spans

    const int64_t n_tokens;
    const size_t  n_questions;
    const size_t  n_options;
};

// the backbone is copied from lm_model_qwen35::graph, without the memory module
lm_model_clef::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(static_cast<const lm_model_clef &>(*params.model)) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    ANET_ASSERT(n_embd_head == hparams.n_embd_head_k());

    anet_tensor * cur;
    anet_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    anet_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = lm_clef_head::build_attn_inp_causal(*this);

    for (int il = 0; il < n_layer; ++il) {
        anet_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(cur, il);
        } else {
            cur = build_layer_attn(inp_attn, cur, inp_pos, il);
        }

        cur = anet_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        anet_tensor * ffn_residual = cur;

        cur = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = anet_add(ctx0, cur, ffn_residual);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    // the head is always evaluated, so that the graph has the same nodes for every batch
    cur = model.head.build(*this, cur);

    res->t_embd = cur;
}

// causal mask by batch order: the tokens of an image share the same position
class llm_graph_input_attn_clef : public llm_graph_input_attn_no_cache {
public:
    using llm_graph_input_attn_no_cache::llm_graph_input_attn_no_cache;

    void set_input(const lm_ubatch * ubatch) override {
        const int64_t n_kv     = self_attn_mask.raw->ne[0];
        const int64_t n_tokens = ubatch->n_tokens;

        const auto fill_mask = [&](auto * data, auto zero, auto ninf) {
            for (int64_t i1 = 0; i1 < n_tokens; ++i1) {
                for (int64_t i0 = 0; i0 < n_kv; ++i0) {
                    const bool visible = i0 <= i1 && ubatch->seq_id[i0][0] == ubatch->seq_id[i1][0];
                    data[i1 * n_kv + i0] = visible ? zero : ninf;
                }
            }
        };

        ANET_ASSERT(anet_backend_buffer_is_host(self_attn_mask.raw->buffer));
        if (self_attn_mask.raw->type == ANET_TYPE_F16) {
            fill_mask((anet_fp16_t *) self_attn_mask.raw->data, anet_fp32_to_fp16(0.0f), anet_fp32_to_fp16(-INFINITY));
        } else {
            fill_mask((float *) self_attn_mask.raw->data, 0.0f, -INFINITY);
        }
    }
};

// same as build_attn_inp_no_cache(), with a causal mask even if the batch is processed by the encoder path
llm_graph_input_attn_no_cache * lm_clef_head::build_attn_inp_causal(const llm_graph_context & ctx) {
    auto inp = std::make_unique<llm_graph_input_attn_clef>(ctx.hparams, ctx.cparams);

    const auto type_mask = ctx.cparams.flash_attn ? ANET_TYPE_F16 : ANET_TYPE_F32;

    inp->self_attn_mask.raw = anet_new_tensor_4d(ctx.ctx0, type_mask, ANET_PAD(ctx.n_tokens, 256), ctx.n_tokens, 1, 1);
    anet_set_input(inp->self_attn_mask.raw);
    ctx.cb(inp->self_attn_mask.raw, "self_kq_mask", -1);

    return (llm_graph_input_attn_no_cache *) ctx.res->add_input(std::move(inp));
}

anet_tensor * lm_model_clef::graph::build_layer_attn(
        llm_graph_input_attn_no_cache * inp,
        anet_tensor *                   cur,
        anet_tensor *                   inp_pos,
        int                             il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    // the Q projection outputs query + gate
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);

    anet_tensor * Qcur = anet_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        anet_element_size(Qcur_full) * n_embd_head * 2,
        anet_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = anet_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    anet_tensor * gate = anet_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        anet_element_size(Qcur_full) * n_embd_head * 2,
        anet_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        anet_element_size(Qcur_full) * n_embd_head);

    Vcur = anet_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = anet_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);
    cur = anet_mul(ctx0, cur, anet_sigmoid(ctx0, gate));
    cur = anet_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

// gated delta net over the whole batch, the conv and recurrent states start from zero and are not kept
anet_tensor * lm_model_clef::graph::build_layer_attn_linear(
        anet_tensor * cur,
        int           il) {
    const auto & layer = model.layers[il];

    const int64_t d_inner     = hparams.ssm_d_inner;
    const int64_t head_k_dim  = hparams.ssm_d_state;
    const int64_t num_k_heads = hparams.ssm_n_group;
    const int64_t num_v_heads = hparams.ssm_dt_rank;
    const int64_t head_v_dim  = d_inner / num_v_heads;
    const int64_t n_seqs      = 1;

    anet_tensor * qkv_mixed = build_lora_mm(layer.wqkv, cur);
    qkv_mixed = anet_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_tokens, n_seqs);

    anet_tensor * z = build_lora_mm(layer.wqkv_gate, cur);

    anet_tensor * beta = build_lora_mm(layer.ssm_beta, cur);
    beta = anet_reshape_4d(ctx0, beta, 1, num_v_heads, n_tokens, n_seqs);
    beta = anet_sigmoid(ctx0, beta);

    anet_tensor * alpha = build_lora_mm(layer.ssm_alpha, cur);
    alpha = anet_reshape_3d(ctx0, alpha, num_v_heads, n_tokens, n_seqs);

    anet_tensor * gate = anet_softplus(ctx0, anet_add(ctx0, alpha, layer.ssm_dt));
    gate = anet_mul(ctx0, gate, layer.ssm_a);
    gate = anet_reshape_4d(ctx0, gate, 1, num_v_heads, n_tokens, n_seqs);

    const int64_t conv_kernel_size = layer.ssm_conv1d->ne[0];
    const int64_t conv_channels    = d_inner + 2 * num_k_heads * head_k_dim;

    anet_tensor * conv_states = anet_fill(ctx0, anet_new_tensor_3d(ctx0, ANET_TYPE_F32, conv_kernel_size - 1, conv_channels, n_seqs), 0.0f);
    anet_tensor * conv_input  = anet_concat(ctx0, conv_states, anet_transpose(ctx0, qkv_mixed), 0);

    anet_tensor * conv_out = anet_silu(ctx0, anet_ssm_conv(ctx0, conv_input, layer.ssm_conv1d));
    cb(conv_out, "conv_output_silu", il);

    const int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    const int64_t nb1_qkv = anet_row_size(conv_out->type, qkv_dim);

    anet_tensor * q_conv = anet_view_4d(ctx0, conv_out, head_k_dim, num_k_heads, n_tokens, n_seqs,
            anet_row_size(conv_out->type, head_k_dim), nb1_qkv, nb1_qkv * n_tokens,
            0);
    anet_tensor * k_conv = anet_view_4d(ctx0, conv_out, head_k_dim, num_k_heads, n_tokens, n_seqs,
            anet_row_size(conv_out->type, head_k_dim), nb1_qkv, nb1_qkv * n_tokens,
            head_k_dim * num_k_heads * anet_element_size(conv_out));
    anet_tensor * v_conv = anet_view_4d(ctx0, conv_out, head_v_dim, num_v_heads, n_tokens, n_seqs,
            anet_row_size(conv_out->type, head_v_dim), nb1_qkv, nb1_qkv * n_tokens,
            anet_row_size(conv_out->type, 2 * head_k_dim * num_k_heads));

    q_conv = build_gdn_l2_norm(ctx0, q_conv, hparams.f_norm_rms_eps);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, hparams.f_norm_rms_eps);

    anet_tensor * state = anet_fill(ctx0, anet_new_tensor_4d(ctx0, ANET_TYPE_F32, head_v_dim, head_v_dim, num_v_heads, n_seqs), 0.0f);

    anet_tensor * output = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state).first;
    cb(output, "attn_output", il);

    // gated normalization
    anet_tensor * z_4d = anet_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_tokens, n_seqs);
    output = build_norm(output, layer.ssm_norm, nullptr, LLM_NORM_RMS, il);
    output = anet_mul(ctx0, output, anet_silu(ctx0, z_4d));

    output = anet_reshape_3d(ctx0, output, head_v_dim * num_v_heads, n_tokens, n_seqs);

    cur = build_lora_mm(layer.ssm_out, output);
    cb(cur, "linear_attn_out", il);

    return anet_reshape_2d(ctx0, cur, n_embd, n_tokens);
}

anet_tensor * lm_clef_head::build_head_norm(const llm_graph_context & ctx, anet_tensor * cur, const norm & n) const {
    return ctx.build_norm(cur, n.w, n.b, LLM_NORM, -1);
}

// q: [n_embd_h, n_q], kv: [n_embd_h, n_kv], kq_mask: [n_kv, n_q] or null
anet_tensor * lm_clef_head::build_head_attn(const llm_graph_context & ctx, anet_tensor * q, anet_tensor * kv, const attn & a, anet_tensor * kq_mask) const {
    anet_context * ctx0 = ctx.ctx0;

    const int64_t n_embd_h = q->ne[0];
    const int64_t n_head_h = n_head_decision;
    const int64_t d_head   = n_embd_h / n_head_h;
    const int64_t n_q      = q->ne[1];
    const int64_t n_kv     = kv->ne[1];

    anet_tensor * Qcur = anet_add(ctx0, ctx.build_lora_mm(a.wq, q), a.bq);
    anet_tensor * Kcur = anet_add(ctx0, ctx.build_lora_mm(a.wk, kv), a.bk);
    anet_tensor * Vcur = anet_add(ctx0, ctx.build_lora_mm(a.wv, kv), a.bv);

    Qcur = anet_permute(ctx0, anet_reshape_3d(ctx0, Qcur, d_head, n_head_h, n_q),  0, 2, 1, 3); // [d_head, n_q,  n_head]
    Kcur = anet_permute(ctx0, anet_reshape_3d(ctx0, Kcur, d_head, n_head_h, n_kv), 0, 2, 1, 3); // [d_head, n_kv, n_head]
    Vcur = anet_permute(ctx0, anet_reshape_3d(ctx0, Vcur, d_head, n_head_h, n_kv), 1, 2, 0, 3); // [n_kv, d_head, n_head]
    Vcur = anet_cont(ctx0, Vcur);

    anet_tensor * kq = anet_mul_mat(ctx0, Kcur, Qcur); // [n_kv, n_q, n_head]
    kq = anet_soft_max_ext(ctx0, kq, kq_mask, 1.0f / sqrtf(float(d_head)), 0.0f);

    anet_tensor * cur = anet_mul_mat(ctx0, Vcur, kq); // [d_head, n_q, n_head]
    cur = anet_cont_2d(ctx0, anet_permute(ctx0, cur, 0, 2, 1, 3), n_embd_h, n_q);

    return anet_add(ctx0, ctx.build_lora_mm(a.wo, cur), a.bo);
}

anet_tensor * lm_clef_head::build_head_ffn(const llm_graph_context & ctx, anet_tensor * cur, const head_layer & layer) const {
    anet_context * ctx0 = ctx.ctx0;

    cur = build_head_norm(ctx, cur, layer.ffn_norm);
    cur = anet_add(ctx0, ctx.build_lora_mm(layer.ffn_up, cur), layer.ffn_up_b);
    cur = anet_gelu_erf(ctx0, cur);
    return anet_add(ctx0, ctx.build_lora_mm(layer.ffn_down, cur), layer.ffn_down_b);
}

// ref: JointSchemaHead in joint_schema_model.py of the model repo
anet_tensor * lm_clef_head::build(const llm_graph_context & ctx, anet_tensor * hidden) const {
    anet_context * ctx0 = ctx.ctx0;

    const int64_t n_embd   = hidden->ne[0];
    const int64_t n_tokens = hidden->ne[1];

    auto inp_ptr = std::make_unique<input_decision>(ctx.ubatch, llm_graph_n_spans(ctx.cparams, ctx.ubatch.n_tokens));
    auto * inp   = inp_ptr.get();
    ctx.res->add_input(std::move(inp_ptr));

    const int64_t n_questions = inp->n_questions;
    const int64_t n_options   = inp->n_options;

    inp->tokens          = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_tokens);
    inp->pool_q          = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_tokens, n_questions);
    inp->pool_o          = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_tokens, n_options);
    inp->question_type   = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_questions);
    inp->option_question = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_options);
    inp->option_mask     = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_options, n_questions);
    inp->question_mask   = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_questions, n_questions);
    inp->status          = anet_new_tensor_1d(ctx0, ANET_TYPE_F32, 1);
    for (anet_tensor * t : { inp->tokens, inp->pool_q, inp->pool_o, inp->question_type, inp->option_question, inp->option_mask, inp->question_mask, inp->status }) {
        anet_set_input(t);
    }
    inp->span_option = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_tokens);
    anet_set_input(inp->span_option);

    hidden = build_head_norm(ctx, hidden, hidden_norm);

    anet_tensor * memory = ctx.build_lora_mm(proj_memory, hidden); // [n_embd_h, n_tokens]

    const int64_t n_embd_h = memory->ne[0];

    // hidden state of the last token
    anet_tensor * global = anet_view_2d(ctx0, hidden, n_embd, 1, hidden->nb[1], (n_tokens - 1) * hidden->nb[1]);

    // mean of the hidden states over each span
    anet_tensor * hidden_t = anet_cont(ctx0, anet_transpose(ctx0, hidden));
    anet_tensor * question = anet_mul_mat(ctx0, hidden_t, inp->pool_q); // [n_embd, n_questions]
    anet_tensor * opt_ctx  = anet_mul_mat(ctx0, hidden_t, inp->pool_o); // [n_embd, n_options]

    // mean of the output embeddings of the tokens of each option
    anet_tensor * lexical = anet_get_rows(ctx0, output_lexical, inp->tokens);
    lexical = anet_mul_mat(ctx0, anet_cont(ctx0, anet_transpose(ctx0, lexical)), inp->pool_o); // [n_embd, n_options]

    // one query per option
    anet_tensor * options = ctx.build_lora_mm(proj_option_context, opt_ctx);
    options = anet_add(ctx0, options, ctx.build_lora_mm(proj_option_lexical, lexical));
    options = anet_add(ctx0, options, anet_get_rows(ctx0, ctx.build_lora_mm(proj_option_question, question), inp->option_question));

    // the options read the prompt
    for (uint32_t il = 0; il < n_layer_routing; ++il) {
        const auto & layer = head_layers[il];

        anet_tensor * cur = build_head_attn(ctx,
                build_head_norm(ctx, options, layer.cross_norm),
                build_head_norm(ctx, memory,  layer.cross_norm_kv),
                layer.cross_attn);
        options = anet_add(ctx0, options, cur);
        options = anet_add(ctx0, options, build_head_ffn(ctx, options, layer));
    }
    ctx.cb(options, "decision_options", -1);

    // one vector per question: its text, a summary of its options, the end of the prompt and its type
    anet_tensor * fields = ctx.build_lora_mm(proj_question, question); // [n_embd_h, n_questions]
    {
        // each question weights its own options
        anet_tensor * weights = anet_mul_mat(ctx0, options, fields); // [n_options, n_questions]
        weights = anet_scale(ctx0, weights, 1.0f / sqrtf(float(n_embd_h)));
        weights = anet_soft_max(ctx0, anet_add(ctx0, weights, inp->option_mask));

        anet_tensor * summary = anet_mul_mat(ctx0, anet_cont(ctx0, anet_transpose(ctx0, options)), weights);

        fields = anet_add(ctx0, fields, build_head_norm(ctx, summary, option_summary_norm));
        fields = anet_add(ctx0, fields, ctx.build_lora_mm(proj_global, global));
        fields = anet_add(ctx0, fields, anet_get_rows(ctx0, type_embd, inp->question_type));
    }

    // the questions read each other and the prompt
    for (uint32_t il = n_layer_routing; il < head_layers.size(); ++il) {
        const auto & layer = head_layers[il];

        anet_tensor * cur = build_head_norm(ctx, fields, layer.self_norm);
        fields = anet_add(ctx0, fields, build_head_attn(ctx, cur, cur, layer.self_attn, inp->question_mask));

        cur = build_head_norm(ctx, fields, layer.cross_norm);
        fields = anet_add(ctx0, fields, build_head_attn(ctx, cur, memory, layer.cross_attn));

        fields = anet_add(ctx0, fields, build_head_ffn(ctx, fields, layer));
    }
    fields = build_head_norm(ctx, fields, field_norm);
    ctx.cb(fields, "decision_fields", -1);

    const float eps = 1e-12f;

    // prior: the output embeddings of the option against the question and the end of the prompt
    anet_tensor * anchor = anet_l2_norm(ctx0, anet_add(ctx0, question, global), eps);
    anchor = anet_get_rows(ctx0, anchor, inp->option_question);
    anet_tensor * prior = anet_sum_rows(ctx0, anet_mul(ctx0, anet_l2_norm(ctx0, lexical, eps), anchor)); // [1, n_options]

    // joint: each option against the vector of its question
    options = build_head_norm(ctx, options, option_norm);
    anet_tensor * field = anet_get_rows(ctx0, fields, inp->option_question); // [n_embd_h, n_options]

    anet_tensor * cosine = anet_sum_rows(ctx0, anet_mul(ctx0, anet_l2_norm(ctx0, field, eps), anet_l2_norm(ctx0, options, eps)));

    anet_tensor * features = anet_concat(ctx0, field, options, 0);
    features = anet_concat(ctx0, features, anet_mul(ctx0, field, options), 0);
    features = anet_concat(ctx0, features, anet_abs(ctx0, anet_sub(ctx0, field, options)), 0);

    anet_tensor * residual = anet_add(ctx0, ctx.build_lora_mm(scorer, features), scorer_b);
    residual = anet_gelu_erf(ctx0, residual);
    residual = anet_add(ctx0, ctx.build_lora_mm(scorer_out, residual), scorer_out_b); // [1, n_options]

    auto scale = [&](int i) {
        return anet_view_1d(ctx0, scales, 1, i * anet_element_size(scales));
    };

    anet_tensor * joint = anet_add(ctx0, anet_mul(ctx0, cosine, scale(1)), residual);

    anet_tensor * cur = anet_add(ctx0, anet_mul(ctx0, prior, scale(0)), anet_mul(ctx0, joint, scale(2)));

    // one row per span: the score of an option, 0 for a question
    {
        anet_tensor * span = anet_pad(ctx0, cur, 0, 1, 0, 0);
        span = anet_get_rows(ctx0, span, inp->span_option);
        span = anet_add(ctx0, span, inp->status);
        ctx.cb(span, "result_decision", -1);

        ctx.res->t_embd_span = span;

        anet_build_forward_expand(ctx.gf, span);
    }

    // unused without spans, kept so the graph is never empty
    cur = anet_pad(ctx0, cur, 0, n_tokens - cur->ne[1], 0, 0);
    cur = anet_add(ctx0, cur, inp->status);

    return cur;
}
