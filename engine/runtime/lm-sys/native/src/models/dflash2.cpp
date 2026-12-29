#include "models.h"

#include "lm-impl.h"

void lm_model_dflash::load_tensors_dflash2() {
    LM_LOAD_LOCALS;

    const int64_t rank = hparams.dflash_selector_rank;
    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
        throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
    }
    if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }

    dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

    load_tensors_dflash2_conv();

    LM_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
}

void lm_model_dflash::load_tensors_dflash2_conv() {
    LM_LOAD_LOCALS;

    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }

    const int64_t kernel = hparams.dflash_conv_kernel_size;
    const int64_t groups = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
    }
}

anet_tensor * lm_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        anet_tensor * hidden,
        anet_tensor * dynamic,
        anet_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    ANET_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    ANET_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    anet_context * ctx0 = g.ctx0;
    // anet_cont copies even when the tensor is already contiguous
    if (!anet_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = anet_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!anet_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = anet_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    anet_tensor * blocks = anet_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    anet_tensor * coeffs = anet_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    anet_tensor * coeff_all = anet_view_4d(ctx0, coeffs, 1, n_groups, kernel_size, n_tokens,
            coeffs->nb[0], coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);
    coeff_all = anet_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    anet_tensor * base_side = anet_reshape_4d(ctx0,
            anet_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    anet_tensor * weight_all = anet_add(ctx0, coeff_all, base_side);

    // taps at or past block_size only read the left padding and add nothing
    const int64_t n_taps = std::min(kernel_size, block_size);

    anet_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        anet_tensor * values = blocks;
        if (tap > 0) {
            anet_tensor * previous = anet_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = anet_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = anet_reshape_2d(ctx0, values, hidden_size, n_tokens);

        // Each token stores all taps. Read the selected tap with the token stride.
        anet_tensor * weight = anet_view_2d(ctx0, weight_all, hidden_size, n_tokens,
                weight_all->nb[3], tap * weight_all->nb[2]);

        anet_tensor * term = anet_mul(ctx0, weight, values);
        result = result ? anet_add(ctx0, result, term) : term;
    }
    return result;
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
static void build_dflash2_selector(llm_graph_context & g, const lm_model & model, anet_tensor * tokens) {
    anet_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    ANET_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    ANET_ASSERT(res->t_logits->ne[1] == n_tokens);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;

    anet_tensor * candidates  = anet_top_k(ctx0, res->t_logits, top_k);
    anet_tensor * logits_rows = anet_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
    anet_tensor * unary       = anet_reshape_2d(ctx0,
            anet_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);
    anet_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, res->t_embd);

    // Everything below indexes [.., tokens_per_block, n_blocks]: the block
    // position varies fastest, sequences are the outer dimension.
    anet_tensor * cand_blk  = anet_reshape_3d(ctx0, candidates, top_k, tokens_per_block, n_blocks);
    anet_tensor * unary_blk = anet_reshape_3d(ctx0, unary,      top_k, tokens_per_block, n_blocks);
    anet_tensor * gate_blk  = anet_reshape_3d(ctx0, gate,       rank,  tokens_per_block, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, anet_tensor * pred_ids) {
        anet_tensor * cand_run = anet_cont(ctx0, anet_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
        anet_tensor * unary_run = anet_cont(ctx0, anet_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        anet_tensor * gate_run = anet_cont(ctx0, anet_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        anet_tensor * successor = anet_reshape_4d(ctx0,
                anet_get_rows(ctx0, model.dflash_selector_next, anet_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        anet_tensor * predecessor = anet_reshape_4d(ctx0,
                anet_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        anet_tensor * gate_bcast = anet_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        anet_tensor * cond  = anet_mul(ctx0, predecessor, gate_bcast);
        anet_tensor * score = anet_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = anet_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        anet_tensor * unary_bcast = anet_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = anet_add(ctx0, score, unary_bcast);
        if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            score = anet_scale(ctx0, anet_tanh(ctx0, anet_scale(ctx0, score, 1.0f / cap)), cap);
        }

        anet_tensor * row = anet_concat(ctx0,
                anet_cast(ctx0, cand_run, ANET_TYPE_F32),
                anet_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return anet_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    anet_tensor * packed = anet_fill(ctx0,
            anet_new_tensor_3d(ctx0, ANET_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
        anet_tensor * anchor_ids = anet_cont_1d(ctx0,
                anet_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = anet_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        anet_tensor * prev_ids = anet_reshape_1d(ctx0,
                anet_cont(ctx0, anet_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], cand_blk->nb[1])),
                top_k * (block_size - 2) * n_blocks);
        packed = anet_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
    }

    packed = anet_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    anet_build_forward_expand(g.gf, packed);
}

lm_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.has_embd() || ubatch.embd_row) {
        build_inject();
        return;
    }

    anet_tensor * inp_tokens = build_inp_tokens();
    anet_tensor * cur        = build_layers(inp_tokens);

    build_logits(cur);

    build_dflash2_selector(*this, model, inp_tokens);
}
