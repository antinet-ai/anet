#pragma once

#include "native/include/lm.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct lm_model;
struct lm_sampler;
struct lm_ext_mtp_speculative;
struct lm_vocab;

#include "wrapper_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

lm_ext_status lm_ext_json_schema_to_grammar(
    const char * schema_json,
    bool force_gbnf,
    char ** out_grammar);

struct lm_sampler * lm_ext_sampler_init_grammar(
    const struct lm_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root);

struct lm_sampler * lm_ext_sampler_init_grammar_lazy(
    const struct lm_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_words,
    size_t num_trigger_words,
    const lm_token * trigger_tokens,
    size_t num_trigger_tokens);

struct lm_sampler * lm_ext_sampler_init_grammar_lazy_patterns(
    const struct lm_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_patterns,
    size_t num_trigger_patterns,
    const lm_token * trigger_tokens,
    size_t num_trigger_tokens);

lm_ext_status lm_ext_sampler_accept(struct lm_sampler * sampler, lm_token token);

// A copy of `sampler` in the same state, or null where it could not be made.
struct lm_sampler * lm_ext_sampler_clone(const struct lm_sampler * sampler);

// Fit model/context params to device memory (wraps the runtime's common_fit_params).
// Returns common_params_fit_status as an int: 0 = success, 1 = failure, 2 = error.
int lm_ext_fit_params(
    const char * path_model,
    struct lm_model_params * mparams,
    struct lm_context_params * cparams,
    float * tensor_split,
    struct lm_model_tensor_buft_override * tensor_buft_overrides,
    size_t * margins,
    uint32_t n_ctx_min,
    enum anet_log_level log_level);

void lm_ext_memory_breakdown_print(const struct lm_context * ctx);

struct lm_ext_mtp_speculative * lm_ext_mtp_speculative_init(
    struct lm_context * ctx_tgt,
    struct lm_context * ctx_dft,
    int32_t n_max,
    int32_t n_min,
    float p_min);

void lm_ext_mtp_speculative_free(struct lm_ext_mtp_speculative * spec);

lm_ext_status lm_ext_mtp_speculative_begin(
    struct lm_ext_mtp_speculative * spec,
    const lm_token * prompt_tokens,
    size_t prompt_tokens_count);

lm_ext_status lm_ext_mtp_speculative_process(
    struct lm_ext_mtp_speculative * spec,
    const struct lm_batch * batch);

lm_ext_status lm_ext_mtp_speculative_draft(
    struct lm_ext_mtp_speculative * spec,
    lm_pos n_past,
    lm_token id_last,
    const lm_token * prompt_tokens,
    size_t prompt_tokens_count,
    lm_token * out_tokens,
    size_t out_tokens_capacity,
    size_t * out_tokens_count);

lm_ext_status lm_ext_mtp_speculative_accept(
    struct lm_ext_mtp_speculative * spec,
    uint16_t n_accepted);

// A block drafter (DFlash or DSpark) beside a target context: the runtime's own speculative
// driver fed from the target's steps, for any number of sequences.
struct lm_ext_block_drafter;

struct lm_ext_block_drafter * lm_ext_block_drafter_init(
    struct lm_context * ctx_tgt,
    struct lm_context * ctx_dft,
    uint32_t n_seq,
    int32_t n_max,
    bool anchor_first);

void lm_ext_block_drafter_free(struct lm_ext_block_drafter * drafter);

// Feeds the drafter the target layers' inputs of the batch the target just decoded, for the
// listed sequences only. Every token of the batch belongs to one sequence.
lm_ext_status lm_ext_block_drafter_process(
    struct lm_ext_block_drafter * drafter,
    const struct lm_batch * batch,
    const lm_seq_id * seq_ids,
    size_t count);

// Drafts up to n_max tokens for each listed sequence in one drafter step. out_tokens holds
// count * n_max tokens; out_counts[i] tokens of row i are valid. A pass that drafts nothing for
// a listed sequence failed.
lm_ext_status lm_ext_block_drafter_draft(
    struct lm_ext_block_drafter * drafter,
    const lm_seq_id * seq_ids,
    const lm_pos * n_pasts,
    const lm_token * id_lasts,
    size_t count,
    lm_token * out_tokens,
    size_t * out_counts);

// The target layers a block drafter reads; returns how many there are and copies at most
// capacity of them.
size_t lm_ext_model_target_layer_ids(
    const struct lm_model * model,
    int32_t * out_layers,
    size_t capacity);

// How a context was made in the end (see lm_context_facts in native/src/lm-ext.h).
struct lm_ext_context_facts {
    bool flash_attn;
    bool is_inspected;
    uint32_t n_attn_caches;
    bool cells_alike;
    enum anet_type type_k;
    enum anet_type type_v;
    bool rotates_k;
    bool rotates_v;
    uint32_t n_swa;
    bool can_cut;
    uint32_t n_rs_seq;
    bool rs_replay;
    uint64_t cache_bytes;
    uint64_t compute_bytes;
};

struct lm_ext_context_facts lm_ext_context_get_facts(const struct lm_context * ctx);

// What a context and its model hold in one type of buffer (see lm_context_memory_part in
// native/src/lm-ext.h). The name lives as long as the program.
struct lm_ext_memory_part {
    const char * buffer_type;
    // False for the memory of a card, also where the card shares it with the processor.
    bool in_host_memory;
    uint64_t model_bytes;
    uint64_t cache_bytes;
    uint64_t state_bytes;
    uint64_t compute_bytes;
};

// Returns how many parts there are and copies at most capacity of them.
size_t lm_ext_context_memory_parts(
    const struct lm_context * ctx,
    struct lm_ext_memory_part * out_parts,
    size_t capacity);

// See lm_context_output_size and lm_context_work_size in native/src/lm-ext.h.
uint64_t lm_ext_context_output_bytes(struct lm_context * ctx, int32_t n_outputs);
uint64_t lm_ext_context_work_bytes(const struct lm_context * ctx);

// See lm_model_host_size and lm_context_host_size in native/src/lm-ext.h.
uint64_t lm_ext_model_host_bytes(const struct lm_model * model);
uint64_t lm_ext_context_host_bytes(const struct lm_context * ctx);

// See lm_context_attn_pos_min in native/src/lm-ext.h.
lm_pos lm_ext_attn_pos_min(const struct lm_context * ctx, lm_seq_id seq_id);

// See lm_errors_keep and lm_errors_take in native/src/lm-impl.h. The text is freed with
// lm_ext_string_free, and is null where memory for it ran out.
void lm_ext_errors_keep(bool keep);
char * lm_ext_errors_take(void);

void lm_ext_string_free(char * ptr);

#ifdef __cplusplus
}
#endif
