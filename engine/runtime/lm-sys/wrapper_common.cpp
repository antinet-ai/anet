#include "wrapper_common.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <stdint.h>
#include <vector>

#include "native/common/common.h"
#include "native/common/fit.h"
#include "native/common/json.h"
#include "native/common/json-schema-to-grammar.h"
#include "native/common/speculative.h"
#include "native/include/lm.h"
#include "native/src/lm-ext.h"
#include "native/src/lm-impl.h"
#include "wrapper_utils.h"

extern "C" lm_ext_status lm_ext_json_schema_to_grammar(
    const char * schema_json,
    bool force_gbnf,
    char ** out_grammar) {
    if (!schema_json || !out_grammar) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }

    *out_grammar = nullptr;
    try {
        const auto schema = common_json::parse(schema_json);
        const auto grammar = json_schema_to_grammar(schema, force_gbnf);
        *out_grammar = lm_ext_dup_string(grammar);
        return *out_grammar ? LM_EXT_STATUS_OK : LM_EXT_STATUS_ALLOCATION_FAILED;
    } catch (const std::exception &) {
        return LM_EXT_STATUS_EXCEPTION;
    }
}

extern "C" void lm_ext_string_free(char * ptr) {
    if (ptr) {
        std::free(ptr);
    }
}

extern "C" struct lm_sampler * lm_ext_sampler_init_grammar(
    const struct lm_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root) {
    try {
        return lm_sampler_init_grammar(vocab, grammar_str, grammar_root);
    } catch (...) {
        return nullptr;
    }
}

extern "C" struct lm_sampler * lm_ext_sampler_init_grammar_lazy(
    const struct lm_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_words,
    size_t num_trigger_words,
    const lm_token * trigger_tokens,
    size_t num_trigger_tokens) {
    try {
        std::vector<std::string> trigger_patterns;
        trigger_patterns.reserve(num_trigger_words);
        for (size_t i = 0; i < num_trigger_words; ++i) {
            const char * word = trigger_words ? trigger_words[i] : nullptr;
            if (word && word[0] != '\0') {
                trigger_patterns.push_back(regex_escape(word));
            }
        }
        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & pattern : trigger_patterns) {
            trigger_patterns_c.push_back(pattern.c_str());
        }
        return lm_sampler_init_grammar_lazy_patterns(
            vocab,
            grammar_str,
            grammar_root,
            trigger_patterns_c.data(),
            trigger_patterns_c.size(),
            trigger_tokens,
            num_trigger_tokens);
    } catch (...) {
        return nullptr;
    }
}

extern "C" struct lm_sampler * lm_ext_sampler_init_grammar_lazy_patterns(
    const struct lm_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_patterns,
    size_t num_trigger_patterns,
    const lm_token * trigger_tokens,
    size_t num_trigger_tokens) {
    try {
        return lm_sampler_init_grammar_lazy_patterns(
            vocab,
            grammar_str,
            grammar_root,
            trigger_patterns,
            num_trigger_patterns,
            trigger_tokens,
            num_trigger_tokens);
    } catch (...) {
        return nullptr;
    }
}

extern "C" lm_ext_status lm_ext_sampler_accept(struct lm_sampler * sampler, lm_token token) {
    if (!sampler) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }
    try {
        lm_sampler_accept(sampler, token);
        return LM_EXT_STATUS_OK;
    } catch (const std::exception &) {
        return LM_EXT_STATUS_EXCEPTION;
    } catch (...) {
        return LM_EXT_STATUS_EXCEPTION;
    }
}

extern "C" struct lm_sampler * lm_ext_sampler_clone(const struct lm_sampler * sampler) {
    if (!sampler) {
        return nullptr;
    }
    try {
        return lm_sampler_clone(sampler);
    } catch (...) {
        return nullptr;
    }
}

// Thin pass-through to the runtime's common_fit_params (a C++ symbol in libcommon).
// Returns common_params_fit_status as an int: 0 = success, 1 = failure, 2 = error.
extern "C" int lm_ext_fit_params(
    const char * path_model,
    struct lm_model_params * mparams,
    struct lm_context_params * cparams,
    float * tensor_split,
    struct lm_model_tensor_buft_override * tensor_buft_overrides,
    size_t * margins,
    uint32_t n_ctx_min,
    enum anet_log_level log_level) {
    return static_cast<int>(common_fit_params(
        { path_model },
        mparams,
        cparams,
        tensor_split,
        tensor_buft_overrides,
        margins,
        n_ctx_min,
        /* extra = */ nullptr,
        log_level));
}

extern "C" void lm_ext_memory_breakdown_print(const struct lm_context * ctx) {
    common_memory_breakdown_print(ctx);
}

struct lm_ext_mtp_speculative {
    common_params_speculative params;
    common_speculative * spec = nullptr;
    std::vector<lm_token> prompt;
    std::vector<lm_token> draft;
    size_t last_draft_len = 0;
    bool draft_pending = false;
};

static constexpr lm_seq_id LM_EXT_MTP_SEQ_ID = 0;

static bool lm_ext_mtp_batch_compatible(const struct lm_batch & batch) {
    if (batch.n_tokens <= 0 || !batch.token || batch.embd || !batch.pos || !batch.n_seq_id ||
        !batch.seq_id) {
        return false;
    }
    for (int32_t k = 0; k < batch.n_tokens; ++k) {
        if (batch.n_seq_id[k] != 1 || !batch.seq_id[k] ||
            batch.seq_id[k][0] != LM_EXT_MTP_SEQ_ID) {
            return false;
        }
    }
    return true;
}

// The tokens the target has just read, as the drivers take them: they go by the place, the first
// position and the first sequence of each.
static common_batch lm_ext_batch_of(const struct lm_batch & batch) {
    common_batch res;
    res.tokens.reserve(batch.n_tokens);
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        res.add(batch.token[i], batch.pos[i], batch.seq_id[i][0], batch.logits && batch.logits[i] != 0);
    }
    return res;
}

static void lm_ext_assign_tokens(
    std::vector<lm_token> & dst,
    const lm_token * tokens,
    size_t count) {
    if (count == 0) {
        dst.clear();
        return;
    }
    dst.assign(tokens, tokens + count);
}

extern "C" struct lm_ext_mtp_speculative * lm_ext_mtp_speculative_init(
    struct lm_context * ctx_tgt,
    struct lm_context * ctx_dft,
    int32_t n_max,
    int32_t n_min,
    float p_min) {
    if (!ctx_tgt || !ctx_dft || n_max <= 0 || n_min < 0 || n_min > n_max) {
        return nullptr;
    }

    try {
        auto wrapper = std::make_unique<lm_ext_mtp_speculative>();
        wrapper->params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        wrapper->params.draft.ctx_tgt = ctx_tgt;
        wrapper->params.draft.ctx_dft = ctx_dft;
        wrapper->params.draft.n_max = n_max;
        wrapper->params.draft.n_min = n_min;
        wrapper->params.draft.p_min = p_min;

        wrapper->spec = common_speculative_init(wrapper->params, 1);
        if (!wrapper->spec) {
            return nullptr;
        }

        return wrapper.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void lm_ext_mtp_speculative_free(struct lm_ext_mtp_speculative * spec) {
    if (!spec) {
        return;
    }
    if (spec->spec) {
        common_speculative_free(spec->spec);
        spec->spec = nullptr;
    }
    delete spec;
}

extern "C" lm_ext_status lm_ext_mtp_speculative_begin(
    struct lm_ext_mtp_speculative * spec,
    const lm_token * prompt_tokens,
    size_t prompt_tokens_count) {
    if (!spec || !spec->spec || (!prompt_tokens && prompt_tokens_count > 0)) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }

    try {
        lm_ext_assign_tokens(spec->prompt, prompt_tokens, prompt_tokens_count);
        spec->last_draft_len = 0;
        spec->draft_pending = false;
        common_speculative_begin(spec->spec, LM_EXT_MTP_SEQ_ID, spec->prompt);
        return LM_EXT_STATUS_OK;
    } catch (...) {
        return LM_EXT_STATUS_EXCEPTION;
    }
}

extern "C" lm_ext_status lm_ext_mtp_speculative_process(
    struct lm_ext_mtp_speculative * spec,
    const struct lm_batch * batch) {
    if (!spec || !spec->spec || !batch) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }
    if (!lm_ext_mtp_batch_compatible(*batch)) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }

    try {
        return common_speculative_process(spec->spec, lm_ext_batch_of(*batch))
            ? LM_EXT_STATUS_OK
            : LM_EXT_STATUS_EXCEPTION;
    } catch (...) {
        return LM_EXT_STATUS_EXCEPTION;
    }
}

extern "C" lm_ext_status lm_ext_mtp_speculative_draft(
    struct lm_ext_mtp_speculative * spec,
    lm_pos n_past,
    lm_token id_last,
    const lm_token * prompt_tokens,
    size_t prompt_tokens_count,
    lm_token * out_tokens,
    size_t out_tokens_capacity,
    size_t * out_tokens_count) {
    if (!spec || !spec->spec || (!prompt_tokens && prompt_tokens_count > 0) ||
        !out_tokens_count || n_past < 0) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }

    try {
        if (spec->draft_pending) {
            return LM_EXT_STATUS_INVALID_ARGUMENT;
        }
        lm_ext_assign_tokens(spec->prompt, prompt_tokens, prompt_tokens_count);
        spec->draft.clear();
        spec->last_draft_len = 0;

        auto & params = common_speculative_get_draft_params(spec->spec, LM_EXT_MTP_SEQ_ID);
        params = {
            true,
            spec->params.draft.n_max,
            n_past,
            id_last,
            &spec->prompt,
            &spec->draft,
        };

        common_speculative_draft(spec->spec);

        *out_tokens_count = spec->draft.size();
        if (spec->draft.size() > out_tokens_capacity) {
            return LM_EXT_STATUS_ALLOCATION_FAILED;
        }
        if (!spec->draft.empty() && !out_tokens) {
            return LM_EXT_STATUS_INVALID_ARGUMENT;
        }
        if (!spec->draft.empty()) {
            std::memcpy(out_tokens, spec->draft.data(), spec->draft.size() * sizeof(lm_token));
        }
        spec->last_draft_len = spec->draft.size();
        spec->draft_pending = !spec->draft.empty();
        return LM_EXT_STATUS_OK;
    } catch (...) {
        return LM_EXT_STATUS_EXCEPTION;
    }
}

extern "C" lm_ext_status lm_ext_mtp_speculative_accept(
    struct lm_ext_mtp_speculative * spec,
    uint16_t n_accepted) {
    if (!spec || !spec->spec) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }
    if (!spec->draft_pending || n_accepted > spec->last_draft_len) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }

    try {
        common_speculative_accept(spec->spec, LM_EXT_MTP_SEQ_ID, n_accepted);
        spec->last_draft_len = 0;
        spec->draft_pending = false;
        return LM_EXT_STATUS_OK;
    } catch (...) {
        return LM_EXT_STATUS_EXCEPTION;
    }
}

struct lm_ext_block_drafter {
    common_params_speculative params;
    common_speculative * spec = nullptr;
    uint32_t n_seq = 0;
    std::vector<lm_tokens> results;
};

// The target may go on without a drafter, and copies the rows a drafter reads for nobody then.
static void lm_ext_stop_copying_rows(struct lm_context * ctx_tgt, const struct lm_context * ctx_dft) {
    const lm_model * model_dft = lm_get_model(ctx_dft);
    const int32_t * layers = lm_model_target_layer_ids(model_dft);
    for (uint32_t i = 0; i < lm_model_target_layer_ids_n(model_dft); ++i) {
        lm_set_embeddings_layer_inp(ctx_tgt, (uint32_t) layers[i], false);
    }
    lm_set_embeddings_layer_inp_attn(ctx_tgt, false);
}

extern "C" struct lm_ext_block_drafter * lm_ext_block_drafter_init(
    struct lm_context * ctx_tgt,
    struct lm_context * ctx_dft,
    uint32_t n_seq,
    int32_t n_max,
    bool anchor_first) {
    if (!ctx_tgt || !ctx_dft || n_seq == 0 || n_max <= 0) {
        return nullptr;
    }

    try {
        auto drafter = std::make_unique<lm_ext_block_drafter>();
        drafter->params.types = { anchor_first ? COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK : COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
        drafter->params.draft.ctx_tgt = ctx_tgt;
        drafter->params.draft.ctx_dft = ctx_dft;
        drafter->params.draft.n_max = n_max;
        drafter->params.draft.n_min = 0;
        drafter->params.draft.p_min = 0.0f;
        drafter->n_seq = n_seq;
        drafter->results.resize(n_seq);

        drafter->spec = common_speculative_init(drafter->params, n_seq);
        if (!drafter->spec) {
            lm_ext_stop_copying_rows(ctx_tgt, ctx_dft);
            return nullptr;
        }

        return drafter.release();
    } catch (...) {
        lm_ext_stop_copying_rows(ctx_tgt, ctx_dft);
        return nullptr;
    }
}

extern "C" void lm_ext_block_drafter_free(struct lm_ext_block_drafter * drafter) {
    if (!drafter) {
        return;
    }
    if (drafter->spec) {
        common_speculative_free(drafter->spec);
        drafter->spec = nullptr;

        lm_ext_stop_copying_rows(drafter->params.draft.ctx_tgt, drafter->params.draft.ctx_dft);
    }
    delete drafter;
}

extern "C" lm_ext_status lm_ext_block_drafter_process(
    struct lm_ext_block_drafter * drafter,
    const struct lm_batch * batch,
    const lm_seq_id * seq_ids,
    size_t count) {
    if (!drafter || !drafter->spec || !batch || !batch->token || batch->embd || !batch->pos || !batch->seq_id || !seq_ids) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }

    try {
        // The driver finds the target's layer rows by their place in the batch, so the batch
        // keeps its length. It passes over a token whose sequence it does not know.
        std::vector<bool> is_read(drafter->n_seq, false);
        for (size_t i = 0; i < count; ++i) {
            if (seq_ids[i] < 0 || (uint32_t) seq_ids[i] >= drafter->n_seq) {
                return LM_EXT_STATUS_INVALID_ARGUMENT;
            }
            is_read[seq_ids[i]] = true;
        }
        common_batch read_batch = lm_ext_batch_of(*batch);
        for (auto & token : read_batch.tokens) {
            if (token.seq_id < 0 || (uint32_t) token.seq_id >= drafter->n_seq || !is_read[token.seq_id]) {
                token.seq_id = -1;
            }
        }

        return common_speculative_process(drafter->spec, read_batch)
            ? LM_EXT_STATUS_OK
            : LM_EXT_STATUS_EXCEPTION;
    } catch (...) {
        return LM_EXT_STATUS_EXCEPTION;
    }
}

extern "C" lm_ext_status lm_ext_block_drafter_draft(
    struct lm_ext_block_drafter * drafter,
    const lm_seq_id * seq_ids,
    const lm_pos * n_pasts,
    const lm_token * id_lasts,
    size_t count,
    lm_token * out_tokens,
    size_t * out_counts) {
    if (!drafter || !drafter->spec || !seq_ids || !n_pasts || !id_lasts || !out_tokens || !out_counts) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }

    try {
        const lm_tokens no_prompt;
        for (size_t i = 0; i < count; ++i) {
            const lm_seq_id seq_id = seq_ids[i];
            if (seq_id < 0 || (uint32_t) seq_id >= drafter->n_seq || n_pasts[i] < 0) {
                return LM_EXT_STATUS_INVALID_ARGUMENT;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            const lm_seq_id seq_id = seq_ids[i];
            drafter->results[seq_id].clear();
            auto & params = common_speculative_get_draft_params(drafter->spec, seq_id);
            params = {};
            params.drafting = true;
            params.n_max    = drafter->params.draft.n_max;
            params.pos0     = n_pasts[i];
            params.id_last  = id_lasts[i];
            params.prompt   = &no_prompt;
            params.result   = &drafter->results[seq_id];
        }

        common_speculative_draft(drafter->spec);

        // The driver says nothing of a decode that failed, it only drafts nothing.
        for (size_t i = 0; i < count; ++i) {
            if (drafter->results[seq_ids[i]].empty()) {
                return LM_EXT_STATUS_EXCEPTION;
            }
        }

        const size_t n_max = (size_t) drafter->params.draft.n_max;
        for (size_t i = 0; i < count; ++i) {
            const auto & result = drafter->results[seq_ids[i]];
            const size_t n = std::min(result.size(), n_max);
            std::memcpy(out_tokens + i * n_max, result.data(), n * sizeof(lm_token));
            out_counts[i] = n;
        }
        return LM_EXT_STATUS_OK;
    } catch (...) {
        // A sequence still marked would be drafted for in the next pass too, with a prompt that
        // no longer exists.
        for (size_t i = 0; i < count; ++i) {
            common_speculative_get_draft_params(drafter->spec, seq_ids[i]).drafting = false;
        }
        return LM_EXT_STATUS_EXCEPTION;
    }
}

extern "C" size_t lm_ext_model_target_layer_ids(
    const struct lm_model * model,
    int32_t * out_layers,
    size_t capacity) {
    if (!model) {
        return 0;
    }
    const uint32_t n = lm_model_target_layer_ids_n(model);
    const int32_t * layers = lm_model_target_layer_ids(model);
    if (out_layers && layers) {
        std::memcpy(out_layers, layers, std::min<size_t>(n, capacity) * sizeof(int32_t));
    }
    return n;
}

extern "C" struct lm_ext_context_facts lm_ext_context_get_facts(const struct lm_context * ctx) {
    const lm_context_facts facts = lm_context_get_facts(ctx);

    lm_ext_context_facts res = {};
    res.flash_attn    = facts.flash_attn;
    res.is_inspected  = facts.is_inspected;
    res.n_attn_caches = facts.n_attn_caches;
    res.cells_alike   = facts.cells_alike;
    res.type_k        = facts.type_k;
    res.type_v        = facts.type_v;
    res.rotates_k     = facts.rotates_k;
    res.rotates_v     = facts.rotates_v;
    res.n_swa         = facts.n_swa;
    res.can_cut       = facts.can_cut;
    res.n_rs_seq      = facts.n_rs_seq;
    res.rs_replay     = facts.rs_replay;
    res.cache_bytes   = facts.cache_bytes;
    res.compute_bytes = facts.compute_bytes;
    return res;
}

static bool lm_ext_buft_in_host_memory(anet_backend_buffer_type_t buft) {
    if (anet_backend_buft_is_host(buft)) {
        return true;
    }
    anet_backend_dev_t dev = anet_backend_buft_get_device(buft);
    if (!dev) {
        return true;
    }
    const auto type = anet_backend_dev_type(dev);
    return type == ANET_BACKEND_DEVICE_TYPE_CPU || type == ANET_BACKEND_DEVICE_TYPE_ACCEL;
}

extern "C" size_t lm_ext_context_memory_parts(
    const struct lm_context * ctx,
    struct lm_ext_memory_part * out_parts,
    size_t capacity) {
    const auto parts = lm_context_get_memory_parts(ctx);
    for (size_t i = 0; i < std::min(parts.size(), capacity); ++i) {
        const auto & part = parts[i];
        out_parts[i] = {
            anet_backend_buft_name(part.buft),
            lm_ext_buft_in_host_memory(part.buft),
            part.model,
            part.cache,
            part.state,
            part.compute,
        };
    }
    return parts.size();
}

extern "C" uint64_t lm_ext_context_output_bytes(struct lm_context * ctx, int32_t n_outputs) {
    return lm_context_output_size(ctx, n_outputs);
}

extern "C" uint64_t lm_ext_context_work_bytes(const struct lm_context * ctx) {
    return lm_context_work_size(ctx);
}

extern "C" uint64_t lm_ext_model_host_bytes(const struct lm_model * model) {
    return lm_model_host_size(model);
}

extern "C" uint64_t lm_ext_context_host_bytes(const struct lm_context * ctx) {
    return lm_context_host_size(ctx);
}

extern "C" void lm_ext_errors_keep(bool keep) {
    lm_errors_keep(keep);
}

extern "C" char * lm_ext_errors_take(void) {
    return lm_ext_dup_string(lm_errors_take());
}

extern "C" lm_pos lm_ext_attn_pos_min(const struct lm_context * ctx, lm_seq_id seq_id) {
    return lm_context_attn_pos_min(ctx, seq_id);
}
