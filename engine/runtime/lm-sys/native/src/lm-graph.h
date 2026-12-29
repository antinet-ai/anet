#pragma once

#include "lm-arch.h"
#include "lm-batch.h"
#include "lm-hparams.h"
#include "lm-adapter.h"
#include "lm-ext.h"

#include <cstdint>
#include <cstdlib>
#include <vector>
#include <memory>
#include <set>
#include <functional>
#include <map>

struct anet_cgraph;
struct anet_context;
struct anet_tensor;

struct lm_cparams;
struct lm_layer;
struct lm_model;
struct lm_prec_policy;
struct lm_hadamard;

class lm_moe_cache;
struct lm_weight_scales;

struct lm_memory_context_i;

class lm_kv_cache_context;
class lm_kv_cache_dsa_context;
class lm_kv_cache_dsa_iswa_context;
class lm_kv_cache_msa_context;
class lm_kv_cache_dsv4_raw_context;
class lm_kv_cache_dsv4_context;
class lm_kv_cache_iswa_context;
class lm_memory_recurrent_context;
class lm_memory_hybrid_context;
class lm_memory_hybrid_iswa_context;

// certain models (typically multi-modal) can produce different types of graphs
enum llm_graph_type {
    LLM_GRAPH_TYPE_DEFAULT,
    LLM_GRAPH_TYPE_ENCODER,
    LLM_GRAPH_TYPE_DECODER,
    LLM_GRAPH_TYPE_DECODER_MTP,
};

enum llm_fused_op {
    LLM_FUSED_OP_FLASH_ATTN,
    LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    LLM_FUSED_OP_DSV4_HC_PRE,
    LLM_FUSED_OP_DSV4_HC_COMB,
    LLM_FUSED_OP_DSV4_HC_POST,
    LLM_FUSED_OP_TOP_K_MASK,
    LLM_FUSED_OP_CONV_2D_DW,
    LLM_FUSED_OP_OUT_PROD,
};

enum llm_ffn_op_type : int {
    LLM_FFN_NONE = 0,           // sentinel: unset; archs must assign before use
    LLM_FFN_SILU,
    LLM_FFN_GELU,
    LLM_FFN_GELU_ERF,
    LLM_FFN_RELU,
    LLM_FFN_RELU_SQR,
    LLM_FFN_SWIGLU,
    LLM_FFN_GEGLU,
    LLM_FFN_GEGLU_ERF,
    LLM_FFN_REGLU,
    LLM_FFN_SWIGLU_OAI_MOE,
    LLM_FFN_SITU,           // kimi-k3
};

enum llm_ffn_gate_type {
    LLM_FFN_SEQ,
    LLM_FFN_PAR, // ffn_gate is parallel to ffn_up
};

enum llm_norm_type {
    LLM_NORM,
    LLM_NORM_RMS,
    LLM_NORM_GROUP,
};

// TODO: tmp - need something better to pass the data from the encoder to the decoder
struct lm_cross {
    // the output embeddings from the encoder as a anet tensor
    // TODO: this needs more work to be correct, for now copy the embeddings data to host memory
    //anet_tensor * t_embd = nullptr;

    int64_t n_embd = 0;
    int64_t n_enc  = 0;

    // embeddings data copied to host memory (tmp)
    std::vector<float> v_embd;

    // needed to construct the cross-attention mask in the decoder
    std::vector<std::set<lm_seq_id>> seq_ids_enc;
};

struct llm_graph_params;

//
// llm_graph_input
//

class llm_graph_input_i {
public:
    llm_graph_input_i() {
        const char * LM_GRAPH_INPUT_DEBUG = getenv("LM_GRAPH_INPUT_DEBUG");
        debug = LM_GRAPH_INPUT_DEBUG ? atoi(LM_GRAPH_INPUT_DEBUG) : 0;
    }

    virtual ~llm_graph_input_i() = default;

    virtual void set_input(const lm_ubatch * ubatch) = 0;

    // return true if the resulting input tensors using the provided graph parameters would be
    //   the same as the previous input tensors that we have currently stored in the object
    virtual bool can_reuse(const llm_graph_params & params) {
        // returning false here by default will prevent from reusing the graph if the check
        //   for the input type has not been implemented yet
        ANET_UNUSED(params);
        return false;
    }
protected:
    // env: LM_GRAPH_INPUT_DEBUG
    int debug = 0;
};

using llm_graph_input_ptr = std::unique_ptr<llm_graph_input_i>;

class llm_graph_input_embd : public llm_graph_input_i {
public:
    llm_graph_input_embd(int64_t n_embd) : n_embd(n_embd) {}
    virtual ~llm_graph_input_embd() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * tokens       = nullptr; // I32 [n_batch]
    anet_tensor * embd         = nullptr; // F32 [n_embd, n_batch]
    anet_tensor * mixed_tokens = nullptr; // I32 [n_tok_rows], mixed path: ids of the token rows
    anet_tensor * mixed_slots  = nullptr; // I64 [n_tok_rows], mixed path: batch index of the token rows
    anet_tensor * mixed_embd   = nullptr; // F32 [n_embd, n_batch], mixed path: embd rows, token rows are overwritten
    anet_tensor * scale_rows   = nullptr; // F32 [1, n_batch], per-row scale: scale_tok for token rows, 1 for embd rows
    anet_tensor * embd_rows    = nullptr; // I32 [n_batch], embd row path: rows of ctx_other's layer input device buffer

    float scale_tok = 1.0f;

    const int64_t n_embd = 0;
};

// similar to llm_graph_input_embd but with an additional hidden state input, fed from ubatch.embd_state
class llm_graph_input_embd_h : public llm_graph_input_i {
public:
    llm_graph_input_embd_h(int64_t n_embd, int64_t n_embd_state) : n_embd(n_embd), n_embd_state(n_embd_state) {}
    virtual ~llm_graph_input_embd_h() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * tokens = nullptr; // I32 [n_batch]
    anet_tensor * embd   = nullptr; // F32 [n_embd, n_batch]
    anet_tensor * h      = nullptr; // F32 [n_embd_state, n_batch], the host input or the rows gathered with h_rows
    anet_tensor * h_rows = nullptr; // I32 [n_batch], rows of the h_nextn device buffer of ctx_state_src, nullptr on the host path

    const int64_t n_embd       = 0;
    const int64_t n_embd_state = 0;
};

// original batch index of each ubatch token, used as set_rows destination rows
class llm_graph_input_batch_idxs : public llm_graph_input_i {
public:
    llm_graph_input_batch_idxs() = default;
    virtual ~llm_graph_input_batch_idxs() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * idxs = nullptr; // I64 [n_batch]
};

class llm_graph_input_pos : public llm_graph_input_i {
public:
    llm_graph_input_pos(uint32_t n_pos_per_embd, lm_rope_section_order rope_section_order = LM_ROPE_SECTION_ORDER_TYXZ)
        : n_pos_per_embd(n_pos_per_embd), rope_section_order(rope_section_order) {}
    virtual ~llm_graph_input_pos() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * pos = nullptr; // I32 [n_batch]

    const uint32_t n_pos_per_embd = 1;
    const lm_rope_section_order rope_section_order = LM_ROPE_SECTION_ORDER_TYXZ;
};

// temperature tuning, used by llama4
class llm_graph_input_attn_temp : public llm_graph_input_i {
public:
    llm_graph_input_attn_temp(uint32_t n_attn_temp_floor_scale, float f_attn_temp_scale, float f_attn_temp_offset, bool attn_temp_pow = false)
        : n_attn_temp_floor_scale(n_attn_temp_floor_scale), f_attn_temp_scale(f_attn_temp_scale), f_attn_temp_offset(f_attn_temp_offset), attn_temp_pow(attn_temp_pow) {}
    virtual ~llm_graph_input_attn_temp() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * attn_scale = nullptr; // F32 [n_batch]

    const uint32_t n_attn_temp_floor_scale;
    const float    f_attn_temp_scale;
    const float    f_attn_temp_offset;
    const bool     attn_temp_pow;
};

class llm_graph_input_pos_bucket : public llm_graph_input_i {
public:
    llm_graph_input_pos_bucket(const lm_hparams & hparams) : hparams(hparams) {}
    virtual ~llm_graph_input_pos_bucket() = default;

    void set_input(const lm_ubatch * ubatch) override;

    anet_tensor * pos_bucket = nullptr; // I32 [n_batch, n_batch]

    const lm_hparams hparams;
};

class llm_graph_input_pos_bucket_kv : public llm_graph_input_i {
public:
    llm_graph_input_pos_bucket_kv(
            const lm_hparams & hparams,
            const lm_kv_cache_context * mctx) : hparams(hparams), mctx(mctx) {}
    virtual ~llm_graph_input_pos_bucket_kv() = default;

    void set_input(const lm_ubatch * ubatch) override;

    anet_tensor * pos_bucket = nullptr; // I32 [n_kv, n_batch]

    const lm_hparams hparams;

    const lm_kv_cache_context * mctx;
};

class llm_graph_input_out_ids : public llm_graph_input_i {
public:
    llm_graph_input_out_ids(
            const lm_hparams & hparams,
            const lm_cparams & cparams,
            uint32_t n_outputs) : hparams(hparams), cparams(cparams), n_outputs(n_outputs) {}
    virtual ~llm_graph_input_out_ids() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * out_ids; // I32 [n_outputs]

    const lm_hparams hparams;
    const lm_cparams cparams;

    const uint32_t n_outputs;
};

// random expert ids for the MoE GEMMs, for benchmarks only (env: LM_MOE_RANDOM_ROUTING)
class llm_graph_input_moe_ids : public llm_graph_input_i {
public:
    llm_graph_input_moe_ids(int64_t n_expert) : n_expert(n_expert) {}
    virtual ~llm_graph_input_moe_ids() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * ids = nullptr; // I32 [n_expert_used_max, n_tokens]

    const int64_t n_expert;
};

// true if the device of the buffer does not use it in place: a CPU buffer, or a host buffer that the GPU does not accept
// the ops that read the buffer run on the CPU, or on a GPU after a copy
bool llm_graph_buffer_cpu_only(anet_backend_buffer_t buf);

// max number of spans (questions and options) read by a decision head in one ubatch
// the head is sized for this many spans, its compute buffer grows with n_tokens * n_spans
#define LM_MAX_DECISION_SPANS 1024

// true if the context pools spans instead of sequences
bool llm_graph_pools_spans(const lm_cparams & cparams);

// max spans accepted in one ubatch, one of the limits above
uint32_t llm_graph_n_spans_max(const lm_cparams & cparams);

// number of spans a graph for a ubatch of n_tokens is sized for
// at most n_tokens, since a span has 1 token or more
uint32_t llm_graph_n_spans(const lm_cparams & cparams, uint32_t n_tokens);

// number of pooled rows, fixed when pooling spans to avoid a realloc
int64_t llm_graph_n_pooled(const lm_cparams & cparams, const lm_ubatch & ubatch);

// the spans to pool, empty if pooling per sequence
std::vector<lm_ubatch_span> llm_graph_pooling_spans(const lm_cparams & cparams, const lm_ubatch & ubatch);

class llm_graph_input_mean : public llm_graph_input_i {
public:
    llm_graph_input_mean(const lm_cparams & cparams) : cparams(cparams) {}
    virtual ~llm_graph_input_mean() = default;

    void set_input(const lm_ubatch * ubatch) override;

    anet_tensor * mean; // F32 [n_batch, n_batch]

    const lm_cparams cparams;
};

class llm_graph_input_cls : public llm_graph_input_i {
public:
    llm_graph_input_cls(const lm_cparams & cparams, const llm_arch arch) : cparams(cparams), arch(arch) {}
    virtual ~llm_graph_input_cls() = default;

    void set_input(const lm_ubatch * ubatch) override;

    anet_tensor * cls; // I32 [n_batch]

    const lm_cparams cparams;
    const llm_arch arch;
};

class llm_graph_input_rs : public llm_graph_input_i {
public:
    llm_graph_input_rs(const lm_memory_recurrent_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_rs() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * s_copy;  // I32 [n_rs]

    // views of s_copy, computed once per graph
    // and shared across layers which use build_rs
    anet_tensor * s_copy_main; // I32 [n_seqs]
    anet_tensor * s_copy_tail; // I32 [n_rs - 1]

    // rs_replay: the ubatch first replays the kept pending tokens of the last ubatch (none is a no-op)
    bool          has_rep  = false;
    int64_t       n_conv   = 0;       // conv window columns, the widest conv of the model
    int64_t       n_pend   = 0;       // pending slots per seq
    int64_t       n_rep_stride = 1;
    anet_tensor * rep_n    = nullptr; // I32 [n_seqs], kept pending tokens
    anet_tensor * rep_cols = nullptr; // I32 [n_conv, n_seqs], conv history columns of the window after the kept tokens

    // views of rep_cols for the delta-net conv and the PLE conv windows, computed once per graph and shared across layers
    anet_tensor * rep_cols_r = nullptr;
    anet_tensor * rep_cols_p = nullptr;

    void set_input_rep(const lm_memory_recurrent_context * mctx, const lm_ubatch * ubatch);

    const lm_memory_recurrent_context * mctx;

    // used in view offsets, need to match for valid graph reuse
    uint32_t head;
    int32_t rs_z;

    // the states are read from the cache, see lm_memory_recurrent_context::get_rs_in_place
    bool rs_in_place;

    // rows to gather, shared by all layers; empty when rs_in_place
    anet_tensor * s_copy_rows; // I32 [n_rs] or [0]
};

class llm_graph_input_cross_embd : public llm_graph_input_i {
public:
    llm_graph_input_cross_embd(
            const lm_cross * cross) : cross(cross) {}
    virtual ~llm_graph_input_cross_embd() = default;

    void set_input(const lm_ubatch * ubatch) override;

    anet_tensor * cross_embd; // F32 [n_embd, n_outputs_enc]

    const lm_cross * cross;
};

// KQ mask and the optional per-sequence cell rows of a unified cache (see anet_flash_attn_ext_rows)
// the mask has two shapes depending on whether `rows` is used:
//   rows != nullptr: [n_kv_rows, n_batch/n_slices, 1, n_slices]
//   rows == nullptr: [n_kv,      n_batch/n_stream, 1, n_stream]
struct llm_attn_mask {
    anet_tensor * raw  = nullptr;
    anet_tensor * rows = nullptr; // I32 [n_kv_rows, n_slices]
    uint32_t      n_kv = 0;

    // fill every token of a sequence with the mask row of its first token (dspark draft blocks)
    bool block_uniform = false;
};

class llm_graph_input_attn_no_cache : public llm_graph_input_i {
public:
    llm_graph_input_attn_no_cache(const lm_hparams & hparams, const lm_cparams & cparams) :
        hparams(hparams),
        cparams(cparams) {
    }
    ~llm_graph_input_attn_no_cache() = default;

    void set_input(const lm_ubatch * ubatch) override;

    // n_tokens == n_batch, n_kv == n_tokens padded to 256
    llm_attn_mask self_attn_mask;
    llm_attn_mask self_attn_mask_swa;

    const lm_hparams hparams;
    const lm_cparams cparams;
};

class llm_graph_input_attn_kv : public llm_graph_input_i {
public:
    llm_graph_input_attn_kv(
            const lm_hparams & hparams,
            const lm_cparams & cparams,
            const lm_kv_cache_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_kv() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * get_k_idxs() const { return self_k_idxs; }
    anet_tensor * get_v_idxs() const { return self_v_idxs; }

    anet_tensor * self_k_idxs = nullptr; // I64 [n_batch]
    anet_tensor * self_v_idxs = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    llm_attn_mask self_attn_mask;

    // note: assumes v_rot^2 == I
    std::vector<anet_tensor *> self_k_rot;
    std::vector<anet_tensor *> self_v_rot;

    // note: these have to be copies because in order to be able to reuse a graph, its inputs
    //       need to carry these parameters with them. otherwise, they can point to freed
    //       llm_graph_params from a previous batch, causing stack-use-after-return
    const lm_hparams hparams;
    const lm_cparams cparams;

    const lm_kv_cache_context * mctx;
};

// V-less input for the KV cache
class llm_graph_input_attn_k : public llm_graph_input_i {
public:
    llm_graph_input_attn_k(
            const lm_hparams & hparams,
            const lm_cparams & cparams,
            const lm_kv_cache_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    // like can_reuse, but does not re-bind mctx
    bool can_reuse_impl(const llm_graph_params & params);

    anet_tensor * get_k_idxs() const { return self_k_idxs; }

    anet_tensor * self_k_idxs = nullptr; // I64 [n_batch]

    llm_attn_mask self_attn_mask;

    const lm_hparams hparams;
    const lm_cparams cparams;

    const lm_kv_cache_context * mctx;
};

class llm_graph_input_attn_k_dsa : public llm_graph_input_i {
public:
    llm_graph_input_attn_k_dsa(
            const lm_hparams & hparams,
            const lm_cparams & cparams,
            const lm_kv_cache_dsa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k_dsa() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    // like can_reuse, but does not re-bind mctx
    bool can_reuse_impl(const llm_graph_params & params);

    anet_tensor * get_k_idxs_mla() const { return self_k_idxs_mla; }
    anet_tensor * get_k_idxs_lid() const { return self_k_idxs_lid; }

    anet_tensor * self_k_idxs_mla = nullptr; // I64 [n_batch]
    anet_tensor * self_k_idxs_lid = nullptr; // I64 [n_batch]

    llm_attn_mask self_attn_mask_mla;
    llm_attn_mask self_attn_mask_lid;

    std::vector<anet_tensor *> self_k_rot_lid;

    const lm_hparams hparams;
    const lm_cparams cparams;

    const lm_kv_cache_dsa_context * mctx;
};

// DSA input (full-attention layers + indexer) with K-only input for the SWA layers
class llm_graph_input_attn_k_dsa_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_k_dsa_iswa(
            std::unique_ptr<llm_graph_input_attn_k_dsa> inp_dsa,
            std::unique_ptr<llm_graph_input_attn_k>     inp_swa,
            const lm_kv_cache_dsa_iswa_context *     mctx) :
        inp_dsa(std::move(inp_dsa)),
        inp_swa(std::move(inp_swa)),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k_dsa_iswa() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    llm_graph_input_attn_k_dsa * get_dsa() const { return inp_dsa.get(); }
    llm_graph_input_attn_k     * get_swa() const { return inp_swa.get(); }

    std::unique_ptr<llm_graph_input_attn_k_dsa> inp_dsa;
    std::unique_ptr<llm_graph_input_attn_k>     inp_swa;

    const lm_kv_cache_dsa_iswa_context * mctx;
};

// standard K/V attention input against the base cache, plus destination indices for the indexer key cache
class llm_graph_input_attn_kv_msa : public llm_graph_input_attn_kv {
public:
    llm_graph_input_attn_kv_msa(
            const lm_hparams & hparams,
            const lm_cparams & cparams,
            const lm_kv_cache_msa_context * mctx);
    ~llm_graph_input_attn_kv_msa() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * get_k_idxs_idx() const { return self_k_idxs_idx; }

    anet_tensor * self_k_idxs_idx = nullptr; // I64 [n_batch]

    const lm_kv_cache_msa_context * mctx_msa;
};

class llm_graph_input_attn_kv_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_kv_iswa(
            const lm_hparams & hparams,
            const lm_cparams & cparams,
            const lm_kv_cache_iswa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_kv_iswa() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * get_k_idxs()     const { return self_k_idxs; }
    anet_tensor * get_v_idxs()     const { return self_v_idxs; }
    anet_tensor * get_k_idxs_swa() const { return self_k_idxs_swa; }
    anet_tensor * get_v_idxs_swa() const { return self_v_idxs_swa; }

    anet_tensor * self_k_idxs     = nullptr; // I64 [n_batch]
    anet_tensor * self_v_idxs     = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]
    anet_tensor * self_k_idxs_swa = nullptr; // I64 [n_batch]
    anet_tensor * self_v_idxs_swa = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    llm_attn_mask self_attn_mask;
    llm_attn_mask self_attn_mask_swa;

    std::vector<anet_tensor *> self_k_rot;
    std::vector<anet_tensor *> self_v_rot;

    std::vector<anet_tensor *> self_k_rot_swa;
    std::vector<anet_tensor *> self_v_rot_swa;

    const lm_hparams hparams;
    const lm_cparams cparams;

    const lm_kv_cache_iswa_context * mctx;
};

class llm_graph_input_attn_k_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_k_iswa(
            const lm_hparams & hparams,
            const lm_cparams & cparams,
            const lm_kv_cache_iswa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k_iswa() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * get_k_idxs()     const { return self_k_idxs; }
    anet_tensor * get_k_idxs_swa() const { return self_k_idxs_swa; }

    anet_tensor * self_k_idxs     = nullptr; // I64 [n_batch]
    anet_tensor * self_k_idxs_swa = nullptr; // I64 [n_batch]

    llm_attn_mask self_attn_mask;
    llm_attn_mask self_attn_mask_swa;

    std::vector<anet_tensor *> self_k_rot;
    std::vector<anet_tensor *> self_k_rot_swa;

    const lm_hparams hparams;
    const lm_cparams cparams;

    const lm_kv_cache_iswa_context * mctx;
};

// DSV4 raw graph inputs are SWA-only, but their mask may be stream-shaped
// so raw K can be concatenated with DSV4 compressed K in one attention op.
class llm_graph_input_dsv4_raw {
public:
    llm_graph_input_dsv4_raw(
            const lm_cparams & cparams,
            const lm_kv_cache_dsv4_raw_context * mctx) :
        cparams(cparams),
        mctx(mctx) {
    }

    void set_input(const lm_ubatch * ubatch);

    anet_tensor * get_k_idxs() const { return self_k_idxs; }

    anet_tensor * self_k_idxs = nullptr; // I64 [n_batch]

    llm_attn_mask self_attn_mask;

    std::vector<anet_tensor *> self_k_rot;

    const lm_cparams cparams;

    const lm_kv_cache_dsv4_raw_context * mctx;
};

class llm_graph_input_dsv4 : public llm_graph_input_i {
public:
    struct comp_input {
        anet_tensor * state_pos        = nullptr; // I32 [n_state]
        anet_tensor * state_persist_src_idxs = nullptr; // I32 [n_state_persist]
        anet_tensor * state_persist_dst_idxs = nullptr; // I32 [n_state_persist]
        anet_tensor * state_restore_src_idxs = nullptr; // I32 [n_state_restore]
        anet_tensor * state_restore_dst_idxs = nullptr; // I32 [n_state_restore]
        anet_tensor * state_snapshot_src_idxs = nullptr; // I32 [n_state_snapshot]
        anet_tensor * state_snapshot_dst_idxs = nullptr; // I32 [n_state_snapshot]
        anet_tensor * state_read_idxs  = nullptr; // I32 [ratio*n_state_write]
        anet_tensor * state_write_idxs = nullptr; // I64 [n_state_write]
        anet_tensor * state_write_pos  = nullptr; // I32 [n_state_write]

        anet_tensor * kq_mask    = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]

        std::vector<anet_tensor *> k_rot;
    };

    llm_graph_input_dsv4(
            const lm_cparams & cparams,
            std::unique_ptr<llm_graph_input_dsv4_raw> inp_raw,
            const lm_kv_cache_dsv4_context * mctx) :
        inp_raw(std::move(inp_raw)),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_dsv4() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    llm_graph_input_dsv4_raw * get_raw() const { return inp_raw.get(); }
    const comp_input & get_csa() const { return inp_csa; }
    const comp_input & get_hca() const { return inp_hca; }
    const comp_input & get_lid() const { return inp_lid; }

    std::unique_ptr<llm_graph_input_dsv4_raw> inp_raw;

    comp_input inp_csa;
    comp_input inp_hca;
    comp_input inp_lid;

    const lm_cparams cparams;

    const lm_kv_cache_dsv4_context * mctx;
};

class llm_graph_input_attn_cross : public llm_graph_input_i {
public:
    llm_graph_input_attn_cross(const lm_cross * cross) : cross(cross) {}
    ~llm_graph_input_attn_cross() = default;

    void set_input(const lm_ubatch * ubatch) override;


    llm_attn_mask cross_attn_mask;

    const lm_cross * cross = nullptr;
};

class llm_graph_input_mem_hybrid : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid(
            const lm_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv> inp_attn,
            std::unique_ptr<llm_graph_input_rs>      inp_rs,
            const lm_memory_hybrid_context *      mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv> inp_attn;
    std::unique_ptr<llm_graph_input_rs>      inp_rs;

    llm_graph_input_attn_kv * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs      * get_recr() const { return inp_rs.get(); }

    const lm_cparams cparams;

    const lm_memory_hybrid_context * mctx;
};

class llm_graph_input_mem_hybrid_k : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_k(
            const lm_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_k> inp_attn,
            std::unique_ptr<llm_graph_input_rs>      inp_rs,
            const lm_memory_hybrid_context *      mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_k() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_k> inp_attn;
    std::unique_ptr<llm_graph_input_rs>      inp_rs;

    llm_graph_input_attn_k * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs      * get_recr() const { return inp_rs.get(); }

    const lm_cparams cparams;

    const lm_memory_hybrid_context * mctx;
};

class llm_graph_input_mem_hybrid_iswa : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_iswa(
            const lm_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn,
            std::unique_ptr<llm_graph_input_rs>          inp_rs,
            const lm_memory_hybrid_iswa_context *     mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_iswa() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn;
    std::unique_ptr<llm_graph_input_rs>          inp_rs;

    llm_graph_input_attn_kv_iswa * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs           * get_recr() const { return inp_rs.get(); }

    const lm_cparams cparams;

    const lm_memory_hybrid_iswa_context * mctx;
};

// hybrid iswa memory with a per-head attention bias that depends on the distance from the query to the cell (Inkling)
// the KQ masks are always dense (rows == nullptr) and are filled from the same cells as the distances, so that the bias
// gathered by distance lines up with the mask
class llm_graph_input_mem_hybrid_iswa_rel : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_iswa_rel(
            const lm_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn,
            std::unique_ptr<llm_graph_input_rs>          inp_rs,
            const lm_memory_hybrid_iswa_context *     mctx,
            uint32_t extent,
            uint32_t extent_swa) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        extent(extent),
        extent_swa(extent_swa),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_iswa_rel() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn;
    std::unique_ptr<llm_graph_input_rs>          inp_rs;

    llm_graph_input_attn_kv_iswa * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs           * get_recr() const { return inp_rs.get(); }

    // distance from the token to the cell, extent for the empty, future and more distant cells
    anet_tensor * self_rel_pos     = nullptr; // I32 [n_kv,     n_batch]
    anet_tensor * self_rel_pos_swa = nullptr; // I32 [n_kv_swa, n_batch]

    const uint32_t extent;
    const uint32_t extent_swa;

    const lm_cparams cparams;

    const lm_memory_hybrid_iswa_context * mctx;
};

class llm_graph_input_sampling : public llm_graph_input_i {
public:
    llm_graph_input_sampling(std::map<lm_seq_id, lm_sampler *> samplers) :
        samplers(std::move(samplers)) { }
    virtual ~llm_graph_input_sampling() = default;

    void set_input(const lm_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    std::map<lm_seq_id, lm_sampler *> samplers;
};

//
// llm_graph_result
//

// these objects deliver the result from the graph build process back to the lm_context
// note that the input tensors created for the graph are referenced here - the goal is to be able to populate their
//   specific data, by calling the set_inputs() method
// along with the input tensors, the object also provides commonly used outputs tensors, such as logits, embeddings, etc.
//   these are used by the lm_context to extact the relevant data, based on the compute parameters

// callback that allows us to apply custom logic to each tensor (e.g. anet-alloc, offloading, etc.)
using llm_graph_cb = std::function<void(const lm_ubatch & ubatch, anet_tensor * cur, const char * name, int il)>;

class llm_graph_result;

struct llm_graph_params {
    const lm_model * model = nullptr;

    lm_cparams cparams;

    lm_ubatch ubatch; // note: intentionally make a copy

    llm_graph_type gtype;

    anet_backend_sched_t sched;
    anet_backend_t backend_cpu;

    const lm_adapter_cvec     * cvec;
    const lm_adapter_loras    * loras;
    const lm_memory_context_i * mctx;
    const lm_cross            * cross;
    const lm_moe_cache        * moe_cache;

    anet_tensor * layer_inp_dev = nullptr; // own layer input device buffer (write)
    anet_tensor * layer_inp_src = nullptr; // ctx_other's layer input device buffer (read)
    anet_tensor * h_nextn_dev   = nullptr; // own h_nextn device buffer (write)
    anet_tensor * h_nextn_src   = nullptr; // ctx_state_src's h_nextn device buffer (read)
    const lm_weight_scales * w_scales = nullptr;

    std::map<lm_seq_id, lm_sampler *> samplers;

    static bool samplers_equal(
          const std::map<lm_seq_id, lm_sampler *> & lhs,
          const std::map<lm_seq_id, lm_sampler *> & rhs) {
        if (lhs.size() != rhs.size()) {
            return false;
        }
        for (const auto & [seq_id, sampler] : lhs) {
            auto it = rhs.find(seq_id);
            if (it == rhs.end() || it->second != sampler) {
                return false;
            }
        }
        return true;
    }

    uint32_t n_outputs;

    llm_graph_cb cb;

    llm_graph_result * res;

    // return true if the "other" params would result in a graph with the same topology as with the current params
    //   having the same topology allows us to reuse the graph in some cases
    bool allow_reuse(const llm_graph_params & other) const {
        // first check the ubatch
        bool can_reuse_ubatch =
            ubatch.equal_seqs() == other.ubatch.equal_seqs() &&
            ubatch.n_tokens     == other.ubatch.n_tokens &&
            ubatch.n_seq_tokens == other.ubatch.n_seq_tokens &&
            ubatch.n_seqs       == other.ubatch.n_seqs &&
            ubatch.n_seqs_unq   == other.ubatch.n_seqs_unq &&
            ubatch.is_mixed()   == other.ubatch.is_mixed() &&
            (
                (!ubatch.token && !other.ubatch.token) ||
                (!ubatch.has_embd() && !other.ubatch.has_embd()) ||
                (ubatch.token && other.ubatch.token && ubatch.has_embd() && other.ubatch.has_embd())
            ) &&
            (!ubatch.embd_state == !other.ubatch.embd_state) &&
            (!ubatch.embd_row   == !other.ubatch.embd_row);

        // when we split the batch using "equal_seqs" we have to verify that the participating sequences are the same
        //   the reason is because the set of attention streams would be different for different sequences
        if (can_reuse_ubatch && ubatch.equal_seqs()) {
            if (!ubatch.data) {
                // if the old ubatch does not own it's data, then we cannot guarantee that it is still alive, and
                //   therefore we cannot perform the sequence id check. normally should never happen
                can_reuse_ubatch = false;
            } else {
                for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                    can_reuse_ubatch &= ubatch.seq_id_unq[s] == other.ubatch.seq_id_unq[s];
                }
            }
        }

        if (!can_reuse_ubatch) {
            return false;
        }

        if (n_outputs != other.n_outputs) {
            return false;
        }

        if (!samplers_equal(samplers, other.samplers)) {
            return false;
        }

        if (samplers.size() > 0) {
            if (!ubatch.data || !other.ubatch.data) {
                return false;
            }

            // check that the outputs are the same for all samplers
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (ubatch.output[i]    != other.ubatch.output[i] ||
                    ubatch.seq_id[i][0] != other.ubatch.seq_id[i][0]) {
                    return false;
                }
            }
        }

        // TODO:
        if (cparams.nextn_layer_offset != other.cparams.nextn_layer_offset) {
            return false;
        }

        return
            cparams.embeddings              == other.cparams.embeddings              &&
            cparams.embeddings_nextn        == other.cparams.embeddings_nextn        &&
            cparams.embeddings_nextn_masked == other.cparams.embeddings_nextn_masked &&
            cparams.causal_attn             == other.cparams.causal_attn             &&
            layer_inp_dev == other.layer_inp_dev &&
            layer_inp_src == other.layer_inp_src &&
            h_nextn_dev   == other.h_nextn_dev   &&
            h_nextn_src   == other.h_nextn_src   &&
            model == other.model &&
            gtype == other.gtype &&
            cvec  == other.cvec  &&
            loras == other.loras &&
            cross == other.cross;
    }
};

struct llm_graph_fused_node {
    llm_fused_op op;
    anet_tensor * tensor;
    int il;
};

class llm_graph_result {
public:
    llm_graph_result(int64_t max_nodes);

    virtual ~llm_graph_result() = default;

    anet_tensor * get_inp_tokens()  const { return t_inp_tokens; }
    anet_tensor * get_logits()      const { return t_logits; }
    anet_tensor * get_embd()        const { return t_embd; }
    anet_tensor * get_embd_pooled() const { return t_embd_pooled; }
    anet_tensor * get_embd_span()   const { return t_embd_span; }
    anet_tensor * get_h_nextn()     const { return t_h_nextn; }

    anet_tensor * get_layer_inp(int il) const { return t_layer_inp[il]; }

    anet_cgraph  * get_gf()  const { return gf; }
    anet_context * get_ctx() const { return ctx_compute.get(); }

    int64_t get_max_nodes() const;

    void set_max_nodes(int64_t max_nodes);

    void reset();

    void set_inputs(const lm_ubatch * ubatch);
    void set_outputs(const llm_graph_params & params);

    // try to update the existing graph result using the new graph parameters in order to reuse it
    // this can only be done if we determine that the resulting graph using the new graph parameters
    //   would be identical to the existing graph. in that case, we simply have to update the memory
    //   contexts of the input tensors of the graph and we can reuse it for another computation
    // return true if the graph was updated and can be reused
    bool can_reuse(const llm_graph_params & params);

    llm_graph_input_i * add_input(llm_graph_input_ptr input);

    void add_fused_node(llm_graph_fused_node result);

    // Hadamard-transformed activations, keyed by (input, rotation): folded weights that read the same activation share one transform
    anet_tensor * get_hdmd_input(const anet_tensor * cur, const anet_tensor * rot) const;
    void          set_hdmd_input(const anet_tensor * cur, const anet_tensor * rot, anet_tensor * res);

    const std::vector<llm_graph_fused_node> & get_fused_nodes() const { return fused_nodes; }

    void set_params(const llm_graph_params & params);

    // important graph nodes
    anet_tensor * t_inp_tokens  = nullptr;
    anet_tensor * t_inp_embd    = nullptr; // [n_embd_inp, n_tokens]
    anet_tensor * t_logits      = nullptr;
    anet_tensor * t_embd        = nullptr;
    anet_tensor * t_embd_pooled = nullptr;
    anet_tensor * t_embd_span   = nullptr; // [n_embd_out or 1, n_pooled], one row per span
    anet_tensor * t_h_nextn     = nullptr; // [n_embd, n_outputs] hidden state before final output norm

    std::vector<anet_tensor *> t_layer_inp;

    std::vector<anet_tensor *> t_sampled;
    std::vector<anet_tensor *> t_sampled_probs;
    std::vector<anet_tensor *> t_sampled_logits;
    std::vector<anet_tensor *> t_candidates;

    std::vector<anet_tensor *> t_sampling_all;

    // [0] is the LM_MOE_RANDOM_ROUTING input, the rest are views of it
    std::vector<anet_tensor *> t_moe_ids;

    std::vector<llm_graph_input_ptr> inputs;
    std::vector<llm_graph_fused_node> fused_nodes;

    std::map<std::pair<const anet_tensor *, const anet_tensor *>, anet_tensor *> hdmd_inputs;

    // F32 copies of BF16 activations, see llm_graph_context::build_f32_input()
    std::map<const anet_tensor *, anet_tensor *> f32_inputs;

    anet_context_ptr ctx_compute;

    size_t host_size() const { return buf_compute_meta_size; }

    // memory buffers used to evaluate the model
    std::unique_ptr<uint8_t[]> buf_compute_meta;
    size_t buf_compute_meta_size = 0;

    anet_cgraph * gf;

private:
    int64_t max_nodes;

    // keep a copy of the previous graph parameters
    // we will use this to determine whether the graph can be reused by comparing them with the new parameters
    // note: these are updated after constructing the new graph
    llm_graph_params params;

    // env: LM_GRAPH_RESULT_DEBUG
    int debug = 0;
};

using llm_graph_result_ptr = std::unique_ptr<llm_graph_result>;

//
// llm_graph_context
//

// used in build_rs to properly order writes and avoid unnecessary copies
using llm_graph_get_rows_fn = std::function<anet_tensor * (anet_context *, anet_tensor * states, anet_tensor * ids)>;

struct llm_graph_qkv {
    anet_tensor * q; // [n_embd_head, n_head,    n_tokens]
    anet_tensor * k; // [n_embd_head, n_head_kv, n_tokens]
    anet_tensor * v; // [n_embd_head, n_head_kv, n_tokens]
};

struct llm_graph_amax_src1 {
    anet_tensor * res;     // cur rescaled
    anet_tensor * scale_s; // scale to undo on the matmul result, or nullptr
};

struct llm_graph_context {
    const lm_model & model;

    const lm_hparams & hparams;
    const lm_cparams & cparams;
    const lm_ubatch  & ubatch;

    const lm_prec_policy & prec_policy;

    const int64_t n_embd;
    const int64_t n_layer;
    const int64_t n_layer_nextn;
    const int64_t n_rot;
    const int64_t n_ctx;       // user-specified context size (can be different from n_ctx_train)
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_embd_head_k;
    const int64_t n_embd_k_gqa;
    const int64_t n_embd_head_v;
    const int64_t n_embd_v_gqa;
    const int64_t n_expert;
    const int64_t n_expert_used;

    const float freq_base;
    const float freq_scale;
    const float ext_factor;
    const float attn_factor;
    const float beta_fast;
    const float beta_slow;
    const float norm_eps;
    const float norm_rms_eps;

    const int64_t n_tokens;
    const int64_t n_outputs;
    const int32_t n_ctx_orig; // yarn

    const enum lm_pooling_type pooling_type;
    const enum lm_rope_type    rope_type;

    anet_backend_sched_t sched;

    anet_backend_t backend_cpu; // TODO: needed by build_attn_mha, figure out a way to remove?

    const lm_adapter_cvec     * cvec;
    const lm_adapter_loras    * loras;
    const lm_memory_context_i * mctx;
    const lm_cross            * cross;
    const lm_moe_cache        * moe_cache;

    const lm_hadamard * hdmd;

    anet_tensor * layer_inp_dev;
    anet_tensor * layer_inp_src;
    anet_tensor * h_nextn_dev;
    anet_tensor * h_nextn_src;
    const lm_weight_scales * w_scales;

    std::map<lm_seq_id, lm_sampler *> samplers;

    const llm_graph_cb & cb_func;

    llm_graph_result * res;

    anet_context * ctx0 = nullptr;
    anet_cgraph  * gf   = nullptr;

    llm_graph_context(const llm_graph_params & params);
    virtual ~llm_graph_context() = default;

    void cb(anet_tensor * cur, const char * name, int il) const;

    // true when the last layer must be narrowed to the output rows before the nextn hidden state is captured
    bool crop_before_nextn(const anet_tensor * inp_out_ids) const {
        return inp_out_ids != nullptr && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
    }

    // true when the nextn hidden state must be narrowed to the output rows after it is captured
    bool crop_after_nextn(const anet_tensor * inp_out_ids) const {
        return inp_out_ids != nullptr && cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;
    }

    //
    // common
    //

    anet_tensor * build_cvec(
             anet_tensor * cur,
                     int   il) const;

    // apply the activation-side transform of a Hadamard-folded weight, if any
    anet_tensor * build_hadamard_input(
              anet_tensor * w,
              anet_tensor * cur) const;

    // scale tensor of a weight, nullptr if it has none
    anet_tensor * get_weight_scale(const anet_tensor * w) const;
    anet_tensor * get_input_scale(const anet_tensor * w) const;

    // F32 copy of a BF16 activation, shared by the matmuls that read it with float weights
    anet_tensor * build_f32_input(anet_tensor * cur) const;

    // a + b and a * b, with a BF16 operand first if the other one is F32: the result takes the type of the first operand
    // the operands are swapped only if they have the same shape, so that the broadcast does not change
    anet_tensor * build_add_act(anet_tensor * a, anet_tensor * b) const;
    anet_tensor * build_mul_act(anet_tensor * a, anet_tensor * b) const;

    // do mat_mul, while optionally apply lora and the weight scale
    anet_tensor * build_lora_mm(
              anet_tensor * w,
              anet_tensor * cur) const;

    // do mat_mul_id, while optionally apply lora and the weight scale
    // if slots is set, the experts are selected by slots instead of ids, from the MoE cache of layer il if cached (see lm_moe_cache::build_lookup)
    anet_tensor * build_lora_mm_id(
              anet_tensor * w,   // anet_tensor * as
              anet_tensor * cur, // anet_tensor * b
              anet_tensor * ids,
              anet_tensor * slots  = nullptr,
                     bool   cached = true,
                      int   il     = -1) const;

    // set the precisions of a MUL_MAT_ID with the experts w
    void set_prec_mm_id(anet_tensor * res, const anet_tensor * w) const;

    // rescale `cur` (the src1 of a matmul) by a power of two, computed from its maximum absolute
    // keep both individual values and Q8 activation block sums within F16 range
    llm_graph_amax_src1 build_amax_src1_f16(
              anet_tensor * cur) const;

    anet_tensor * build_norm(
             anet_tensor * cur,
             anet_tensor * mw,
             anet_tensor * mb,
           llm_norm_type   type,
                     int   il) const;


    // compute Q, K, V projections with optional bias and reshape
    // supports both fused wqkv and separate wq/wk/wv paths
    llm_graph_qkv build_qkv(
        const lm_layer & layer,
              anet_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const;

    // Set reshape to false to return contiguous projections before clamp/reshape.
    llm_graph_qkv build_qkv(
        const lm_layer & layer,
              anet_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape = true) const;

    anet_tensor * build_ffn(
             anet_tensor * cur,
             anet_tensor * up,
             anet_tensor * up_b,
             anet_tensor * gate,
             anet_tensor * gate_b,
             anet_tensor * down,
             anet_tensor * down_b,
             anet_tensor * act_scales,
         llm_ffn_op_type   type_op,
       llm_ffn_gate_type   type_gate,
                     int   il) const;

    // build MoE FFN without bias tensors
    anet_tensor * build_moe_ffn(
             anet_tensor * cur,
             anet_tensor * gate_inp,
             anet_tensor * up_exps,
             anet_tensor * gate_exps,
             anet_tensor * down_exps,
             anet_tensor * exp_probs_b,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
         llm_ffn_op_type   type_op,
                    bool   norm_w,
                   float   w_scale,
            lm_expert_gating_func_type gating_op,
                     int   il,
             anet_tensor * probs_in = nullptr,
             anet_tensor * gate_up_exps = nullptr,
             anet_tensor * selected_experts_in = nullptr,
             anet_tensor * post_exp_norm = nullptr,
                   float   post_exp_norm_eps = 1e-5f) const;

    anet_tensor * build_moe_ffn(
             anet_tensor * cur,
             anet_tensor * gate_inp,
             anet_tensor * gate_inp_b,
             anet_tensor * up_exps,
             anet_tensor * up_exps_b,
             anet_tensor * gate_exps,
             anet_tensor * gate_exps_b,
             anet_tensor * down_exps,
             anet_tensor * down_exps_b,
             anet_tensor * exp_probs_b,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
         llm_ffn_op_type   type_op,
                    bool   norm_w,
                   float   w_scale,
            lm_expert_gating_func_type gating_op,
                     int   il,
             anet_tensor * probs_in = nullptr,
             anet_tensor * gate_up_exps = nullptr,
             anet_tensor * gate_up_exps_b = nullptr,
             anet_tensor * selected_experts_in = nullptr,
             anet_tensor * post_exp_norm = nullptr,
                   float   post_exp_norm_eps = 1e-5f) const;

    //
    // inputs
    //

    // tok_scale: applied to token rows only
    anet_tensor * build_inp_embd(anet_tensor * tok_embd, float tok_scale = 1.0f) const;

    // the state input of an MTP graph: rows of the h_nextn device buffer of ctx_state_src (see lm_set_ctx_state_src()),
    // or uploaded from ubatch.embd_state
    anet_tensor * build_inp_embd_state(llm_graph_input_embd_h * inp, int64_t n_embd_state) const;

    anet_tensor * build_inp_pos() const;

    // applies the RoPE of layer il, cur is returned as is if the layer has none
    anet_tensor * build_rope(anet_tensor * cur, anet_tensor * pos, int il) const;

    // same, for the lightning indexer
    anet_tensor * build_rope_indexer(anet_tensor * cur, anet_tensor * pos, int il) const;
    anet_tensor * build_inp_attn_scale() const;
    anet_tensor * build_inp_out_ids() const;
    anet_tensor * build_inp_mean() const;
    anet_tensor * build_inp_cls() const;
    anet_tensor * build_inp_moe_ids(int64_t n_used, int64_t n_rows) const;

    anet_tensor * build_inp_cross_embd() const;
    anet_tensor * build_inp_pos_bucket_enc() const;
    anet_tensor * build_inp_pos_bucket_dec() const;
    anet_tensor * build_pos_bias(anet_tensor * pos_bucket, anet_tensor * attn_rel_b) const;

    //
    // attention
    //

    anet_tensor * build_attn_mha(
            anet_tensor * q,       // [n_embd_head_q, n_head_q, n_tokens]
            anet_tensor * k,       // [n_embd_head_k, n_head_k, n_tokens]
            anet_tensor * v,       // [n_embd_head_v, n_head_v, n_tokens] (v_trans = false)
            anet_tensor * kq_mask,
            anet_tensor * kv_rows, // [n_kv, n_stream], k and v are shared by the streams
            anet_tensor * bias,    // [n_bins, n_head_q, n_tokens] or [n_kv, n_tokens, n_head_kv, n_stream]
            anet_tensor * bias_idxs,
            anet_tensor * sinks,   // [n_head_q]
            anet_tensor * v_mla,   // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                int64_t   n_kv_max,
                  float   kq_scale,
                    int   il,
            anet_tensor * k_scale = nullptr,
            anet_tensor * v_scale = nullptr) const;

    void build_attn_gather_file_kv(anet_tensor *& k, anet_tensor *& v, anet_tensor *& kv_rows) const;

    llm_graph_input_attn_no_cache * build_attn_inp_no_cache() const;

    anet_tensor * build_attn(
            llm_graph_input_attn_no_cache * inp,
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            anet_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            anet_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            anet_tensor * kq_b,
            anet_tensor * sinks, // [n_head_q]
            anet_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_kv * build_attn_inp_kv() const;

    anet_tensor * build_attn(
            llm_graph_input_attn_kv * inp,
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            anet_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            anet_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            anet_tensor * kq_b,
            anet_tensor * sinks, // [n_head_q]
            anet_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v] // TODO: remove
                  float   kq_scale,
                    int   il,
            anet_tensor * mask  = nullptr,
            anet_tensor * top_k = nullptr) const;

    llm_graph_input_attn_k  * build_attn_inp_k() const;

    anet_tensor * build_attn(
            llm_graph_input_attn_k * inp,
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            anet_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            anet_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            anet_tensor * kq_b,
            anet_tensor * sinks, // [n_head_q]
            anet_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k_dsa * build_attn_inp_k_dsa() const;

    llm_graph_input_attn_k_dsa_iswa * build_attn_inp_k_dsa_iswa() const;

    llm_graph_input_attn_kv_msa * build_attn_inp_kv_msa(bool msa_enabled) const;

    anet_tensor * build_attn(
            llm_graph_input_attn_k_dsa * inp,
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            anet_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            anet_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            anet_tensor * kq_b,
            anet_tensor * sinks, // [n_head_q]
            anet_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
            anet_tensor * top_k, // [n_indexer_top_k, n_tokens]
                  float   kq_scale,
                    int   il) const;

    // anet_top_k_mask with top_k viewed in the row layout of kq_mask, see anet.h
    anet_tensor * build_fused_top_k_mask(
            anet_tensor * kq_mask, // [n_kv, n_tokens/n_stream, 1, n_stream]
            anet_tensor * top_k,   // [n_top, n_tokens]
                    int   il) const;

    // kq_mask with only the cells named by top_k left visible, for sparse attention
    anet_tensor * build_top_k_mask(
            anet_tensor * kq_mask, // [n_kv, n_tokens/n_stream, 1, n_stream]
            anet_tensor * top_k,   // [n_top, n_tokens]
                    int   il) const;

    llm_graph_input_attn_kv_iswa * build_attn_inp_kv_iswa() const;

    llm_graph_input_dsv4 * build_inp_dsv4() const;

    // note: if k_cur or v_cur are not provided, they will not be stored in the memory
    anet_tensor * build_attn(
            llm_graph_input_attn_kv_iswa * inp,
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            anet_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens] optional
            anet_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens] optional
            anet_tensor * kq_b,
            anet_tensor * sinks, // [n_head_q]
            anet_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k_iswa * build_attn_inp_k_iswa() const;

    // note: if k_cur is not provided, it will not be stored in the memory
    // note: the K cache is used as V (MLA-style attention)
    anet_tensor * build_attn(
            llm_graph_input_attn_k_iswa * inp,
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            anet_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens] optional
            anet_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens] optional
            anet_tensor * kq_b,
            anet_tensor * sinks, // [n_head_q]
            anet_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_cross * build_attn_inp_cross() const;

    anet_tensor * build_attn(
            llm_graph_input_attn_cross * inp,
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            anet_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            anet_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            anet_tensor * kq_b,
            anet_tensor * sinks, // [n_head_q]
            anet_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    //
    // recurrent
    //

    // TODO: move this implementation to lm_memory_recurrent.
    //       this is analogous to lm_kv_cache::cpy_k / cpy_v
    //       when moving, avoid passing `anet_cgraph` - only pass `anet_context`. would likely need to split the
    //         implementation in 2 separate methods. the goal is to avoid calling `anet_build_forward_expand` in
    //         `lm_memory_recurrent`
    // note: same rules as the build_rs overload below (readers before the store, one call per state tensor per graph)
    anet_tensor * build_rs(
            anet_tensor * s,
            anet_tensor * state_copy,
            anet_tensor * state_copy_main,
                int32_t   state_size,
                int32_t   n_seqs,
               uint32_t   n_rs,
               uint32_t   rs_head,
               uint32_t   rs_size,
                int32_t   rs_zero,
            const llm_graph_get_rows_fn & get_state_rows = nullptr,
                   bool   in_place = false,
                   bool   from_cache = true) const;

    llm_graph_input_rs * build_rs_inp() const;

    // the returned states can be a view of the cache, so callers must follow 2 rules:
    // - expand every reader of the returned tensor before the store into s (the rwkv token shift gets this only from the expand order)
    // - call it once per state tensor per graph: a second call would gather rows that the first already moved into [head, head + n_seqs)
    anet_tensor * build_rs(
            llm_graph_input_rs * inp,
            anet_tensor * s,
                int32_t   state_size,
                int32_t   n_seqs,
            const llm_graph_get_rows_fn & get_state_rows = nullptr,
                   bool   gathered = false) const; // gathered: always read a copy, never the cache

    // store the conv history of the ubatch cells, the last n_cols columns of conv_x {n_cols + n_seq_tokens, channels, n_seqs},
    // at byte offset offs of each row of s, and with n_rs_seq > 0 once per rollback slot of this ubatch
    void build_conv_state_store(
            llm_graph_input_rs * inp,
            anet_tensor * s,
            anet_tensor * conv_x,
                int64_t   n_cols,
                 size_t   offs) const;

    anet_tensor * build_rwkv_token_shift_load(
        llm_graph_input_rs * inp,
        const lm_ubatch & ubatch,
                       int   il) const;

    anet_tensor * build_rwkv_token_shift_store(
             anet_tensor * token_shift,
      const lm_ubatch & ubatch,
                     int   il) const;
    //
    // hybrid
    //

    llm_graph_input_mem_hybrid * build_inp_mem_hybrid() const;
    llm_graph_input_mem_hybrid_k * build_inp_mem_hybrid_k() const;

    llm_graph_input_mem_hybrid_iswa * build_inp_mem_hybrid_iswa() const;

    // extent, extent_swa: the distance that the bias tables of the full and the SWA layers stop at
    llm_graph_input_mem_hybrid_iswa_rel * build_inp_mem_hybrid_iswa_rel(
            uint32_t extent,
            uint32_t extent_swa) const;

    anet_tensor * build_attn(
            llm_graph_input_mem_hybrid_iswa_rel * inp,
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            anet_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            anet_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            anet_tensor * bias, // [n_bins, n_head_q, n_tokens] or [n_kv, n_tokens, n_head_kv, n_stream]
            anet_tensor * sinks, // [n_head_q]
                  float   kq_scale,
                    int   il) const;

    // make the outputs F32 with BF16 activations, and build the rest of the graph in F32
    void build_out_f32() const;

    //
    // pooling
    //

    void build_pooling(
            anet_tensor * cls,
            anet_tensor * cls_b,
            anet_tensor * cls_out,
            anet_tensor * cls_out_b,
            anet_tensor * cls_norm) const;

    //
    // logits
    //

    void build_logits() const;

    //
    // sampling (backend sampling)
    //

    void build_sampling() const;

    // write enabled layer inputs into layer_inp_dev at their batch rows
    void build_layer_inp_dev() const;

    // write the unmasked h_nextn rows into h_nextn_dev at their batch rows
    void build_h_nextn_dev() const;

    //
    // dense (out)
    //

    void build_dense_out(
            anet_tensor * dense_2,
            anet_tensor * dense_2_b,
            anet_tensor * dense_3) const;
};

// TODO: better name
int32_t lm_relative_position_bucket(lm_pos x, lm_pos y, uint64_t n_buckets, bool bidirectional);
