#include "models.h"

void lm_model_dflash::load_hparams_lilicorr(lm_model_loader & ml) {
    ml.get_key(LLM_KV_LILICORR_CANDIDATE_TOPK, hparams.lilicorr_candidate_topk);
    ml.get_key(LLM_KV_LILICORR_NUM_HEADS,      hparams.lilicorr_num_heads);
    ml.get_key(LLM_KV_LILICORR_NUM_LAYERS,     hparams.lilicorr_layers);
    ml.get_key(LLM_KV_LILICORR_VECTOR_EPS,     hparams.lilicorr_vector_eps);
    ml.get_key(LLM_KV_LILICORR_LOGIT_SCALE,    hparams.lilicorr_logit_scale);
    if (hparams.dflash_block_size < 2 || hparams.lilicorr_hidden_size == 0 ||
            hparams.lilicorr_num_heads == 0 || hparams.lilicorr_hidden_size % hparams.lilicorr_num_heads ||
            hparams.lilicorr_candidate_topk == 0 || hparams.lilicorr_layers == 0 ||
            hparams.dflash_selector_top_k > 0 ||
            (uint64_t) hparams.lilicorr_candidate_topk * (hparams.lilicorr_candidate_topk + 1) > hparams.n_embd) {
        throw std::runtime_error("invalid LiLiCorr DFlash metadata");
    }
}

void lm_model_dflash::load_tensors_lilicorr() {
    LM_LOAD_LOCALS;

    const int64_t hidden = hparams.lilicorr_hidden_size;
    const int64_t top_k  = hparams.lilicorr_candidate_topk;
    const int64_t heads  = hparams.lilicorr_num_heads;
    uint32_t factor = 0, mlp = 0;
    ml->get_key(LLM_KV_LILICORR_FACTOR_DIM, factor);
    ml->get_key(LLM_KV_LILICORR_MLP_HIDDEN_SIZE, mlp);
    const int64_t slots = hparams.dflash_block_size - 1;
    const int feature_bid = n_layer_all + hparams.lilicorr_layers;
    if (factor == 0 || mlp == 0 || hparams.lilicorr_layers > layers.size()) {
        throw std::runtime_error("invalid LiLiCorr head dimensions");
    }
    if (hidden != n_embd) {
        lilicorr_token_proj         = create_tensor(tn(LLM_TENSOR_LILICORR_TOKEN_PROJ, "weight"), { n_embd, hidden }, 0);
        lilicorr_token_proj_b       = create_tensor(tn(LLM_TENSOR_LILICORR_TOKEN_PROJ, "bias"),   { hidden },         0);
    }
    lilicorr_pass_hidden_proj       = create_tensor(tn(LLM_TENSOR_LILICORR_PASS_HIDDEN_PROJ, "weight"), { hparams.n_embd, hidden }, 0);
    lilicorr_pass_hidden_proj_b     = create_tensor(tn(LLM_TENSOR_LILICORR_PASS_HIDDEN_PROJ, "bias"),   { hidden },                 0);
    lilicorr_feature_norm           = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", feature_bid), { 5 }, 0);
    lilicorr_feature_norm_b         = create_tensor(tn(LLM_TENSOR_FFN_NORM, "bias", feature_bid),   { 5 }, 0);
    lilicorr_feature_mlp_1          = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", feature_bid), { 5, hidden }, 0);
    lilicorr_feature_mlp_1_b        = create_tensor(tn(LLM_TENSOR_FFN_UP, "bias", feature_bid),   { hidden },    0);
    lilicorr_feature_mlp_3          = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", feature_bid), { hidden, hidden }, 0);
    lilicorr_feature_mlp_3_b        = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias", feature_bid),   { hidden },         0);
    lilicorr_slot_embedding         = create_tensor(tn(LLM_TENSOR_LILICORR_SLOT_EMBD, "weight"), { hidden, slots }, 0);
    lilicorr_rank_embedding         = create_tensor(tn(LLM_TENSOR_LILICORR_RANK_EMBD, "weight"), { hidden, top_k }, 0);
    lilicorr_attention_bias         = create_tensor(tn(LLM_TENSOR_LILICORR_ATTN_BIAS, "bias"), { slots * top_k, slots * top_k, heads }, 0);
    lilicorr_context_proj           = create_tensor(tn(LLM_TENSOR_LILICORR_CONTEXT_PROJ, "weight"), { n_embd, hidden }, 0);
    lilicorr_context_proj_b         = create_tensor(tn(LLM_TENSOR_LILICORR_CONTEXT_PROJ, "bias"),   { hidden },         0);
    for (uint32_t i = 0; i < hparams.lilicorr_layers; ++i) {
        const int bid = n_layer_all + i;
        layers[i].lilicorr_attn_norm       = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", bid), { hidden }, 0);
        layers[i].lilicorr_mlp_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", bid), { hidden },  0);
        layers[i].lilicorr_attn_in_proj    = create_tensor(tn(LLM_TENSOR_LILICORR_ATTN_IN_PROJ, "weight", i), { hidden, 3 * hidden }, 0);
        layers[i].lilicorr_attn_in_proj_b  = create_tensor(tn(LLM_TENSOR_LILICORR_ATTN_IN_PROJ, "bias", i), { 3 * hidden },           0);
        layers[i].lilicorr_attn_out_proj   = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", bid), { hidden, hidden }, 0);
        layers[i].lilicorr_attn_out_proj_b = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "bias", bid), { hidden },           0);
        layers[i].lilicorr_mlp_0           = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", bid), { hidden, mlp }, 0);
        layers[i].lilicorr_mlp_0_b         = create_tensor(tn(LLM_TENSOR_FFN_UP, "bias", bid), { mlp },           0);
        layers[i].lilicorr_mlp_2           = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", bid), { mlp, hidden }, 0);
        layers[i].lilicorr_mlp_2_b         = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias", bid), { hidden },        0);
    }
    lilicorr_output_norm            = create_tensor(tn(LLM_TENSOR_LILICORR_OUTPUT_NORM, "weight"), { hidden }, 0);
    lilicorr_anchor_norm            = create_tensor(tn(LLM_TENSOR_LILICORR_ANCHOR_NORM, "weight"), { hidden }, 0);
    lilicorr_factor_input_proj      = create_tensor(tn(LLM_TENSOR_LILICORR_FACTOR_INPUT_PROJ, "weight"), { 3 * hidden, hidden }, 0);
    lilicorr_factor_input_proj_b    = create_tensor(tn(LLM_TENSOR_LILICORR_FACTOR_INPUT_PROJ, "bias"), { hidden },               0);
    lilicorr_out_head               = create_tensor(tn(LLM_TENSOR_LILICORR_OUT_HEAD, "weight"), { hidden, factor }, 0);
    lilicorr_out_head_b             = create_tensor(tn(LLM_TENSOR_LILICORR_OUT_HEAD, "bias"), { factor },           0);
    lilicorr_in_head                = create_tensor(tn(LLM_TENSOR_LILICORR_IN_HEAD, "weight"), { hidden, factor }, 0);
    lilicorr_in_head_b              = create_tensor(tn(LLM_TENSOR_LILICORR_IN_HEAD, "bias"), { factor },           0);
    lilicorr_anchor_out_head        = create_tensor(tn(LLM_TENSOR_LILICORR_ANCHOR_OUT_HEAD, "weight"), { hidden, factor }, 0);
    lilicorr_anchor_out_head_b      = create_tensor(tn(LLM_TENSOR_LILICORR_ANCHOR_OUT_HEAD, "bias"), { factor },           0);

    load_tensors_dflash2_conv();
}

static void build_lilicorr_scores(llm_graph_context & g, const lm_model & model,
        anet_tensor * tok_embd, anet_tensor * anchors) {
    anet_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t hidden   = hparams.lilicorr_hidden_size;
    const int64_t top_k    = hparams.lilicorr_candidate_topk;
    const int64_t heads    = hparams.lilicorr_num_heads;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    ANET_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    ANET_ASSERT(res->t_logits->ne[1] == n_tokens);
    ANET_ASSERT(anchors && tok_embd);

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = hparams.dflash_block_size;
    const int64_t row_used   = top_k + top_k * top_k;
    const int64_t slots  = block_size - 1;
    const int64_t nodes  = slots * top_k;
    const int64_t factor_dim = model.lilicorr_out_head->ne[1];
    ANET_ASSERT(tokens_per_block == block_size);

    anet_tensor * candidates = anet_top_k(ctx0, res->t_logits, top_k);
    anet_tensor * logits_rows = anet_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
    anet_tensor * candidate_logits = anet_reshape_2d(ctx0,
            anet_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);
    // Rank features and embeddings require candidates in descending logit order.
    anet_tensor * order = anet_argsort(ctx0, candidate_logits, ANET_SORT_ORDER_DESC);
    anet_tensor * candidate_rows = anet_reshape_3d(ctx0, candidates, 1, top_k, n_tokens);
    candidates = anet_reshape_2d(ctx0, anet_get_rows(ctx0, candidate_rows, order), top_k, n_tokens);
    anet_tensor * prob_rows   = anet_reshape_3d(ctx0, anet_soft_max(ctx0, res->t_logits), 1, res->t_logits->ne[0], n_tokens);
    anet_tensor * probs       = anet_reshape_2d(ctx0,
            anet_get_rows(ctx0, prob_rows, candidates), top_k, n_tokens);

    anet_tensor * cand_run  = anet_reshape_3d(ctx0, candidates, top_k, n_tokens / n_blocks, n_blocks);
    anet_tensor * probs_run = anet_reshape_3d(ctx0, probs,      top_k, n_tokens / n_blocks, n_blocks);
    cand_run = anet_cont(ctx0, anet_view_3d(ctx0, cand_run, top_k, slots, n_blocks,
            cand_run->nb[1], cand_run->nb[2], cand_run->nb[1]));
    probs_run = anet_cont(ctx0, anet_view_3d(ctx0, probs_run, top_k, slots, n_blocks,
            probs_run->nb[1], probs_run->nb[2], probs_run->nb[1]));

    anet_tensor * lp = anet_log(ctx0, probs_run);
    anet_tensor * lp_blk = anet_reshape_3d(ctx0, lp, top_k, slots, n_blocks);
    anet_tensor * top_lp = anet_view_3d(ctx0, lp_blk, 1, slots, n_blocks,
            lp_blk->nb[1], lp_blk->nb[2], 0);
    anet_tensor * relative = anet_sub(ctx0, lp_blk, top_lp);
    anet_tensor * feature = anet_reshape_4d(ctx0, lp_blk, 1, top_k, slots, n_blocks);

    anet_tensor * rank = anet_arange(ctx0, 0, top_k, 1);
    rank = anet_repeat(ctx0, anet_reshape_3d(ctx0, rank, top_k, 1, 1), lp_blk);
    anet_tensor * first = anet_scale_bias(ctx0, anet_step(ctx0, rank), -1.0f, 1.0f);

    for (anet_tensor * item : { probs_run, relative,
            anet_scale(ctx0, rank, top_k == 1 ? 0.0f : 1.0f / (top_k - 1)), first }) {
        feature = anet_concat(ctx0, feature, anet_reshape_4d(ctx0, item, 1, top_k, slots, n_blocks), 0);
    }
    feature = anet_reshape_2d(ctx0, feature, 5, nodes * n_blocks);

    anet_tensor * embeds = anet_get_rows(ctx0, tok_embd, anet_reshape_1d(ctx0, cand_run, nodes * n_blocks));
    anet_tensor * token_states = n_embd == hidden ? embeds : anet_add(ctx0, g.build_lora_mm(model.lilicorr_token_proj, embeds), model.lilicorr_token_proj_b);

    anet_tensor * pass_blk = anet_reshape_3d(ctx0, res->t_embd, n_embd, block_size, n_blocks);
    anet_tensor * passes = anet_reshape_2d(ctx0, anet_cont(ctx0, anet_view_3d(ctx0, pass_blk, n_embd, slots, n_blocks,
                pass_blk->nb[1], pass_blk->nb[2], pass_blk->nb[1])),
            n_embd, slots * n_blocks);

    anet_tensor * pass_states = anet_add(ctx0, g.build_lora_mm(model.lilicorr_pass_hidden_proj, passes), model.lilicorr_pass_hidden_proj_b);

    pass_states = anet_reshape_4d(ctx0, pass_states, hidden, 1, slots, n_blocks);
    pass_states = anet_reshape_2d(ctx0, anet_repeat_4d(ctx0, pass_states, hidden, top_k, slots, n_blocks), hidden, nodes * n_blocks);

    anet_tensor * feature_states = anet_norm(ctx0, feature, 1.0e-5f);
    feature_states = anet_add(ctx0, anet_mul(ctx0, feature_states, model.lilicorr_feature_norm), model.lilicorr_feature_norm_b);
    feature_states = anet_silu(ctx0, anet_add(ctx0, g.build_lora_mm(model.lilicorr_feature_mlp_1, feature_states), model.lilicorr_feature_mlp_1_b));
    feature_states = anet_add(ctx0, g.build_lora_mm(model.lilicorr_feature_mlp_3, feature_states), model.lilicorr_feature_mlp_3_b);

    anet_tensor * slot = anet_reshape_4d(ctx0, model.lilicorr_slot_embedding, hidden, 1, slots, 1);
    anet_tensor * rank_embd = anet_reshape_4d(ctx0, model.lilicorr_rank_embedding, hidden, top_k, 1, 1);
    anet_tensor * pos = anet_add(ctx0, anet_repeat_4d(ctx0, slot, hidden, top_k, slots, n_blocks), anet_repeat_4d(ctx0, rank_embd, hidden, top_k, slots, n_blocks));
    pos = anet_reshape_2d(ctx0, pos, hidden, nodes * n_blocks);

    anet_tensor * x = anet_add(ctx0, anet_add(ctx0, token_states, pass_states), feature_states);
    x = anet_add(ctx0, x, pos);
    anet_tensor * anchor_blk = anet_reshape_3d(ctx0, anchors, n_embd, block_size, n_blocks);
    anet_tensor * anchor = anet_reshape_2d(ctx0,
            anet_cont(ctx0, anet_view_3d(ctx0, anchor_blk, n_embd, 1, n_blocks,
                    anchor_blk->nb[1], anchor_blk->nb[2], 0)), n_embd, n_blocks);
    anet_tensor * anchor_state = anet_add(ctx0, g.build_lora_mm(model.lilicorr_context_proj, anchor), model.lilicorr_context_proj_b);

    const int64_t head_dim = hidden / heads;
    for (uint32_t layer = 0; layer < hparams.lilicorr_layers; ++layer) {
        const auto & weights = model.layers[layer];
        anet_tensor * attn_input = anet_mul(ctx0, anet_rms_norm(ctx0, x, hparams.f_norm_rms_eps), weights.lilicorr_attn_norm);
        anet_tensor * qkv = anet_add(ctx0, g.build_lora_mm(weights.lilicorr_attn_in_proj, attn_input), weights.lilicorr_attn_in_proj_b);
        qkv = anet_reshape_3d(ctx0, qkv, 3 * hidden, nodes, n_blocks);
        anet_tensor * q = anet_cont(ctx0, anet_view_4d(ctx0, qkv, head_dim, nodes, heads, n_blocks,
                qkv->nb[1], head_dim * qkv->nb[0], qkv->nb[2], 0));
        anet_tensor * k = anet_cont(ctx0, anet_view_4d(ctx0, qkv, head_dim, nodes, heads, n_blocks,
                qkv->nb[1], head_dim * qkv->nb[0], qkv->nb[2], hidden * qkv->nb[0]));
        anet_tensor * v = anet_view_4d(ctx0, qkv, head_dim, nodes, heads, n_blocks,
                qkv->nb[1], head_dim * qkv->nb[0], qkv->nb[2], 2 * hidden * qkv->nb[0]);
        anet_tensor * attn = anet_soft_max_ext(ctx0, anet_mul_mat(ctx0, k, q), model.lilicorr_attention_bias,
                1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f);
        anet_tensor * joined = anet_out_prod(ctx0, v, anet_transpose(ctx0, attn));
        joined = anet_permute(ctx0, joined, 0, 2, 1, 3);
        anet_tensor * attn_output = anet_cont_2d(ctx0, joined, hidden, nodes * n_blocks);
        attn_output = anet_add(ctx0, g.build_lora_mm(weights.lilicorr_attn_out_proj, attn_output), weights.lilicorr_attn_out_proj_b);
        x = anet_add(ctx0, x, attn_output);
        anet_tensor * mlp = anet_mul(ctx0, anet_rms_norm(ctx0, x, hparams.f_norm_rms_eps), weights.lilicorr_mlp_norm);
        mlp = anet_silu(ctx0, anet_add(ctx0, g.build_lora_mm(weights.lilicorr_mlp_0, mlp), weights.lilicorr_mlp_0_b));
        mlp = anet_add(ctx0, g.build_lora_mm(weights.lilicorr_mlp_2, mlp), weights.lilicorr_mlp_2_b);
        x = anet_add(ctx0, x, mlp);
    }

    x = anet_mul(ctx0, anet_rms_norm(ctx0, x, hparams.f_norm_rms_eps), model.lilicorr_output_norm);
    anchor_state = anet_mul(ctx0, anet_rms_norm(ctx0, anchor_state, hparams.f_norm_rms_eps), model.lilicorr_anchor_norm);
    anet_tensor * anchor_nodes = anet_reshape_3d(ctx0, anchor_state, hidden, 1, n_blocks);
    anchor_nodes = anet_reshape_2d(ctx0, anet_repeat_4d(ctx0, anchor_nodes, hidden, nodes, n_blocks, 1), hidden, nodes * n_blocks);
    anet_tensor * factor_in = anet_concat(ctx0, x, anchor_nodes, 0);
    factor_in = anet_concat(ctx0, factor_in, anet_mul(ctx0, x, anchor_nodes), 0);
    anet_tensor * factors = anet_add(ctx0, g.build_lora_mm(model.lilicorr_factor_input_proj, factor_in), model.lilicorr_factor_input_proj_b);
    factors = anet_silu(ctx0, factors);

    anet_tensor * out = anet_add(ctx0, g.build_lora_mm(model.lilicorr_out_head, factors), model.lilicorr_out_head_b);
    out = anet_reshape_4d(ctx0, anet_l2_norm(ctx0, out, hparams.lilicorr_vector_eps), factor_dim, top_k, slots, n_blocks);

    anet_tensor * in = anet_add(ctx0, g.build_lora_mm(model.lilicorr_in_head, factors), model.lilicorr_in_head_b);
    in = anet_reshape_4d(ctx0, anet_l2_norm(ctx0, in, hparams.lilicorr_vector_eps), factor_dim, top_k, slots, n_blocks);

    anet_tensor * anchor_out = anet_add(ctx0, g.build_lora_mm(model.lilicorr_anchor_out_head, anchor_state), model.lilicorr_anchor_out_head_b);
    anchor_out = anet_l2_norm(ctx0, anchor_out, hparams.lilicorr_vector_eps);
    anchor_out = anet_reshape_3d(ctx0, anchor_out, factor_dim, 1, n_blocks);

    anet_tensor * first_in = anet_cont(ctx0, anet_view_4d(ctx0, in, factor_dim, top_k, 1, n_blocks,
            in->nb[1], in->nb[2], in->nb[3], 0));
    anet_tensor * first_score = anet_scale(ctx0,
            anet_mul_mat(ctx0, first_in, anet_reshape_4d(ctx0, anchor_out, factor_dim, 1, 1, n_blocks)),
            hparams.lilicorr_logit_scale);
    anet_tensor * scores = anet_pad(ctx0,
            anet_reshape_3d(ctx0, first_score, top_k, 1, n_blocks), top_k * top_k - top_k, 0, 0, 0);
    if (slots > 1) {
        anet_tensor * next = anet_cont(ctx0, anet_view_4d(ctx0, in, factor_dim, top_k, slots - 1, n_blocks,
                in->nb[1], in->nb[2], in->nb[3], in->nb[2]));
        anet_tensor * previous = anet_cont(ctx0, anet_view_4d(ctx0, out, factor_dim, top_k, slots - 1, n_blocks,
                out->nb[1], out->nb[2], out->nb[3], 0));
        anet_tensor * score = anet_scale(ctx0, anet_mul_mat(ctx0, next, previous), hparams.lilicorr_logit_scale);
        scores = anet_concat(ctx0, scores,
                anet_reshape_3d(ctx0, score, top_k * top_k, slots - 1, n_blocks), 1);
    }

    anet_tensor * row = anet_concat(ctx0, anet_cast(ctx0, anet_reshape_3d(ctx0, cand_run, top_k, slots, n_blocks),
            ANET_TYPE_F32), scores, 0);
    anet_tensor * packed = anet_pad_ext(ctx0, row, 0, n_embd - row_used, 1, 0, 0, 0, 0, 0);
    packed = anet_reshape_2d(ctx0, packed, n_embd, n_tokens);
    g.cb(packed, "lilicorr_lattice", -1);
    res->t_h_nextn = packed;
    anet_build_forward_expand(g.gf, packed);
}

lm_model_dflash::graph_lilicorr::graph_lilicorr(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.has_embd() || ubatch.embd_row) {
        // Expose context features for retrieval by LiliCorr
        res->t_h_nextn = build_inject();
        return;
    }

    // only a full block per sequence has the anchors the scorer needs
    const bool is_block = ubatch.embd_state && n_tokens == (int64_t) hparams.dflash_block_size * ubatch.n_seqs_unq;

    anet_tensor * inp_tokens = nullptr;
    anet_tensor * inp_anchor = nullptr;
    if (is_block) {
        inp_tokens = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_tokens);
        anet_set_input(inp_tokens);
        res->t_inp_tokens = inp_tokens;

        // inp_anchor passes the context features to the lattice scorer
        auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
        inp->tokens = inp_tokens;
        inp->h = anet_new_tensor_2d(ctx0, ANET_TYPE_F32, n_embd, n_tokens);
        anet_set_input(inp->h);
        inp_anchor = inp->h;
        res->add_input(std::move(inp));
    } else {
        inp_tokens = build_inp_tokens();
    }

    anet_tensor * cur = build_layers(inp_tokens);

    build_logits(cur);

    if (is_block) {
        build_lilicorr_scores(*this, model, get_tok_embd(*this, model), inp_anchor);
    }
}
