#pragma once

// this is a staging header for new the runtime API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "lm.h"

#include <cstdint>
#include <map>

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

LM_API void lm_quant_free(quantize_state_impl * qs);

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
};

// TODO: convert to C-style data structure
using lm_memory_breakdown = std::map<anet_backend_buffer_type_t, lm_memory_breakdown_data>;

LM_API int32_t lm_model_n_expert (const struct lm_model * model);
LM_API int32_t lm_model_n_devices(const struct lm_model * model);

LM_API anet_backend_dev_t lm_model_get_device(const struct lm_model * model, int i);

LM_API lm_memory_breakdown lm_get_memory_breakdown(const struct lm_context * ctx);

// Set whether the context outputs nextn embeddings or not
// If masked == true,  output the embeddings only for the tokens with batch.logits != 0
// If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
LM_API void lm_set_embeddings_nextn(struct lm_context * ctx, bool value, bool masked);

// Select which appended NextN block the DECODER_MTP graph runs (offset past
// the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
// chain multiple trained NextN heads. Default 0 (first head).
LM_API void lm_set_nextn_layer_offset(struct lm_context * ctx, int32_t offset);

// mirrors:
// LM_API float * lm_get_embeddings(struct lm_context * ctx);
LM_API float * lm_get_embeddings_nextn(struct lm_context * ctx);

// LM_API float * lm_get_embeddings_ith(struct lm_context * ctx, int32_t i);
LM_API float * lm_get_embeddings_nextn_ith(struct lm_context * ctx, int32_t i);

// Set whether the context outputs the input embeddings of a specific layer
LM_API void lm_set_embeddings_layer_inp(struct lm_context * ctx, uint32_t lid, bool value);

// mirrors:
// LM_API float * lm_get_embeddings(struct lm_context * ctx);
LM_API float * lm_get_embeddings_layer_inp(struct lm_context * ctx, uint32_t lid);

LM_API lm_context * lm_get_ctx_other(struct lm_context * ctx);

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

    // All caches of the context, recurrent states included.
    uint64_t cache_bytes;
    // The compute buffers of all backends.
    uint64_t compute_bytes;
};

LM_API lm_context_facts lm_context_get_facts(const lm_context * ctx);

// The first position whose attention cells the sequence still holds, in the
// sliding-window layers where the model has them, and -1 for an empty
// sequence. lm_memory_seq_pos_min answers for a hybrid model with the one
// position its recurrent state stands at.
LM_API lm_pos lm_context_attn_pos_min(const lm_context * ctx, lm_seq_id seq_id);
