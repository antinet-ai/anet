#pragma once

// this is a staging header for new the runtime API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "lm.h"
#include "lm-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LM_API std::vector<llm_arch> lm_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LM_API const char * lm_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LM_API llm_arch lm_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LM_API std::string lm_arch_kv_name(llm_arch arch, llm_kv key);

LM_API bool lm_arch_supports_sm_tensor(llm_arch arch);

LM_API bool lm_arch_supports_mixed_batch(llm_arch arch);

// TODO: remove this soon when mtmd moves into liblm
// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a lm_batch_ext_add() error code or -4 (allocation failed)
LM_API int32_t lm_batch_ext_add_embd_tensor(
        lm_batch_ext * batch,
        lm_seq_id seq_id,
        const anet_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// FIXME temporary function for better error messages
LM_API bool lm_arch_supports_save(llm_arch arch);

LM_API bool lm_uses_kv_rows(const struct lm_context * ctx);

// Make the layer inputs enabled with lm_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LM_API bool lm_set_embeddings_layer_inp_attn(struct lm_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to lm_graph_reserve.
LM_API struct anet_cgraph * lm_graph_reserve(
        struct lm_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default anet_type for a given ftype.
LM_API anet_type lm_ftype_get_default_type(lm_ftype ftype);

struct quantize_state_impl;

LM_API quantize_state_impl * lm_quant_init(
        const lm_model * model,
        const lm_model_quantize_params * params);

LM_API void lm_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct lm_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with lm_model_free().
LM_API lm_model * lm_quant_model_from_metadata(const lm_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LM_API bool lm_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const anet_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor
LM_API anet_type lm_quant_get_fallback_type(const anet_tensor * tensor, anet_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use lm_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LM_API void lm_quant_compute_types(
        quantize_state_impl * qs,
        lm_ftype ftype,
        anet_tensor ** tensors,
        anet_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct lm_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct lm_device_memory_data {
    int64_t total;
    int64_t free;
    lm_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    size_t moe_host_experts = 0; // see lm_model_moe_cache_host_experts_size (host only)
    uint32_t moe_borrow_n_tokens = 0; // see lm_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see lm_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see lm_get_compute_shareable
};

// TODO: convert to C-style data structure
using lm_memory_breakdown = std::map<anet_backend_buffer_type_t, lm_memory_breakdown_data>;

LM_API int32_t lm_model_n_expert (const struct lm_model * model);
LM_API int32_t lm_model_n_devices(const struct lm_model * model);

// Number of weight layers for device placement, including NextN and excluding extra KV slots.
LM_API uint32_t lm_model_n_layer_offload(const struct lm_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LM_API size_t lm_model_lazy_size(const struct lm_model * model);

LM_API anet_backend_dev_t lm_model_get_device(const struct lm_model * model, int i);

LM_API lm_memory_breakdown lm_get_memory_breakdown(const struct lm_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LM_API size_t lm_get_memory_available();

// bytes of the host experts that a MoE cache of the model would cache: those of the layers that keep all of their experts in CPU memory
// and are assigned to a GPU, once for layers that share their experts, with their scales
LM_API size_t lm_model_moe_cache_host_experts_size(const struct lm_model * model);

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LM_API uint32_t lm_model_moe_cache_borrow_n_tokens(const struct lm_model * model, anet_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LM_API size_t lm_get_moe_cache_borrow_size(const struct lm_context * ctx, anet_backend_dev_t dev);

// whether the context and one that is paired with it (lm_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LM_API bool lm_get_compute_shareable(const struct lm_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct lm_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LM_API lm_test_moe_cache_borrow_info lm_test_get_moe_cache_borrow_info(const struct lm_context * ctx, anet_backend_dev_t dev);

struct lm_test_moe_cache_host_info {
    int64_t n_slots;       // slots of the host tier, 0 if none
    size_t  device_misses; // experts uploaded by the lookups on the host
    size_t  hits;          // of those, served by the host tier
    size_t  misses;        // of those, read into the host tier
    size_t  fallback;      // of those, read without the host tier
    size_t  large_hits;    // expert tensors that large batches uploaded from the host tier
    size_t  large_misses;  // and from the model files
};

LM_API lm_test_moe_cache_host_info lm_test_get_moe_cache_host_info(const struct lm_context * ctx);

LM_API std::vector<anet_tensor *> lm_memory_get_tensors(const lm_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LM_API std::vector<anet_backend_buffer_t> lm_memory_get_buffers(const lm_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LM_API uint64_t lm_state_seq_compat_id(const lm_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LM_API void lm_model_set_attn_rot(struct lm_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LM_API bool lm_batch_ext_set_pool_span(struct lm_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// An option belongs to the last question before it
enum lm_pool_span_type {
    LM_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LM_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LM_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LM_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LM_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LM_API bool lm_batch_ext_set_pool_span_type(struct lm_batch_ext * batch, int32_t span, enum lm_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LM_API float * lm_get_embeddings_pool_span(struct lm_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LM_API uint32_t lm_n_spans_max(const struct lm_context * ctx);

// max number of spans pooled in one batch
#define LM_MAX_POOL_SPANS 64

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LM_API bool lm_batch_ext_set_attn_scope(struct lm_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LM_API const char * lm_model_decision_label(const struct lm_model * model, uint32_t i);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LM_API std::vector<float> lm_model_decision_calibration(const struct lm_model * model, const char * name);

//
// model/context data extraction
//

// returns pointer to the target-model layer indices
LM_API const int32_t * lm_model_target_layer_ids  (const struct lm_model * model);
// returns the number of extracted layers from target model
LM_API uint32_t        lm_model_target_layer_ids_n(const struct lm_model * model);

// How a context was made in the end, which can differ from what its parameters asked for.
struct lm_context_facts {
    bool flash_attn;

    // False where the context keeps its attention cells in a cache of a kind not looked into here.
    bool is_inspected;

    // The attention caches that hold layers. The fields after it describe their cells, and mean
    // nothing where there is no such cache or where the caches store their cells differently.
    // type_v is ANET_TYPE_COUNT where no values are stored.
    uint32_t n_attn_caches;
    bool     cells_alike;

    anet_type type_k;
    anet_type type_v;
    bool      rotates_k;
    bool      rotates_v;

    // The window of the layers that keep only the cells of their sliding window, and 0 where no
    // layer of the context does.
    uint32_t n_swa;

    // Whether any of the last tokens a sequence read can be taken out of the context's memory again
    // (see lm_memory_i::get_can_cut). True for a context without a memory.
    bool can_cut;
    // The earlier states the context keeps for each sequence to take tokens back where can_cut is
    // false: as many as its parameters asked for, and 0 where the model cannot use them.
    uint32_t n_rs_seq;
    // The states are not kept as copies: the tokens that stay are read again from kept inputs.
    bool     rs_replay;

    // All caches of the context, recurrent states included.
    uint64_t cache_bytes;
    // The compute buffers of all backends.
    uint64_t compute_bytes;
};

LM_API lm_context_facts lm_context_get_facts(const lm_context * ctx);

// What a context and its model hold in one type of buffer, in bytes.
struct lm_context_memory_part {
    anet_backend_buffer_type_t buft;

    size_t model;
    size_t cache;   // everything kept for the sequences but the recurrent states
    size_t state;   // the recurrent states, those kept to take tokens back included
    size_t compute;
};

LM_API std::vector<lm_context_memory_part> lm_context_get_memory_parts(const lm_context * ctx);

// The output buffer of a context, in host memory. For a model loaded without allocations it is
// the one a batch of n_outputs outputs needs.
LM_API size_t lm_context_output_size(lm_context * ctx, int32_t n_outputs);

// What a model and a context hold in host memory beside their buffers: the vocabulary, the plans
// of the graphs, and the account of the cells once all of them are used.
LM_API size_t lm_model_host_size  (const lm_model   * model);
LM_API size_t lm_context_host_size(const lm_context * ctx);

// What the backends keep beside their buffers to compute the last graph of a context. For a
// model loaded without allocations it is the most that any graph the context planned needs.
LM_API size_t lm_context_work_size(const lm_context * ctx);

// The first position whose attention cells the sequence still holds, in the
// sliding-window layers where the model has them, and -1 for an empty
// sequence. lm_memory_seq_pos_min answers for a hybrid model with the one
// position its recurrent state stands at.
LM_API lm_pos lm_context_attn_pos_min(const lm_context * ctx, lm_seq_id seq_id);
// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LM_API uint32_t lm_model_get_tok_embd(const struct lm_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LM_API uint32_t lm_model_get_tok_embd_rows(const struct lm_model * model, const lm_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor
LM_API std::vector<anet_tensor *> lm_quant_get_tensors(const lm_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LM_API uint32_t lm_model_n_tokens_delay(const struct lm_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LM_API bool lm_model_classifier_free_guidance(const struct lm_model * model);
