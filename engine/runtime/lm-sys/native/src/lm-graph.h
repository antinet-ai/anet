#pragma once

#include "lm-arch.h"
#include "lm-batch.h"
#include "lm-hparams.h"
#include "lm-adapter.h"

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

struct lm_memory_context_i;

class lm_kv_cache_context;
class lm_kv_cache_dsa_context;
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
    LLM_FUSED_OP_GDN_AR,
    LLM_FUSED_OP_GDN_CH,
    LLM_FUSED_OP_LIGHTNING_INDEXER,
    LLM_FUSED_OP_DSV4_HC_PRE,
    LLM_FUSED_OP_DSV4_HC_COMB,
    LLM_FUSED_OP_DSV4_HC_POST,
};

enum llm_ffn_op_type : int {
    LLM_FFN_NONE = 0,           // sentinel: unset; archs must assign before use
    LLM_FFN_SILU,
    LLM_FFN_GELU,
    LLM_FFN_RELU,
    LLM_FFN_RELU_SQR,
    LLM_FFN_SWIGLU,
    LLM_FFN_GEGLU,
    LLM_FFN_REGLU,
    LLM_FFN_SWIGLU_OAI_MOE,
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

    anet_tensor * tokens = nullptr; // I32 [n_batch]
    anet_tensor * embd   = nullptr; // F32 [n_embd, n_batch]

    const int64_t n_embd = 0;
};

// similar to llm_graph_input_embd but with an additional hidden state input
class llm_graph_input_embd_h : public llm_graph_input_i {
public:
    llm_graph_input_embd_h(int64_t n_embd) : n_embd(n_embd) {}
    virtual ~llm_graph_input_embd_h() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * tokens = nullptr; // I32 [n_batch]
    anet_tensor * embd   = nullptr; // F32 [n_embd, n_batch]
    anet_tensor * h      = nullptr; // F32 [n_embd, n_batch]

    const int64_t n_embd = 0;
};

class llm_graph_input_pos : public llm_graph_input_i {
public:
    llm_graph_input_pos(uint32_t n_pos_per_embd) : n_pos_per_embd(n_pos_per_embd) {}
    virtual ~llm_graph_input_pos() = default;

    void set_input(const lm_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    anet_tensor * pos = nullptr; // I32 [n_batch]

    const uint32_t n_pos_per_embd = 1;
};

// temperature tuning, used by llama4
class llm_graph_input_attn_temp : public llm_graph_input_i {
public:
    llm_graph_input_attn_temp(uint32_t n_attn_temp_floor_scale, float f_attn_temp_scale, float f_attn_temp_offset)
        : n_attn_temp_floor_scale(n_attn_temp_floor_scale), f_attn_temp_scale(f_attn_temp_scale), f_attn_temp_offset(f_attn_temp_offset) {}
    virtual ~llm_graph_input_attn_temp() = default;

    void set_input(const lm_ubatch * ubatch) override;

    anet_tensor * attn_scale = nullptr; // F32 [n_batch]

    const uint32_t n_attn_temp_floor_scale;
    const float    f_attn_temp_scale;
    const float    f_attn_temp_offset;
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
    anet_tensor * s_copy_main;   // I32 [n_seqs]
    anet_tensor * s_copy_extra;  // I32 [n_rs - n_seqs]

    const lm_memory_recurrent_context * mctx;

    // used in view offsets, need to match for valid graph reuse
    uint32_t head;
    int32_t rs_z;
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

class llm_graph_input_attn_no_cache : public llm_graph_input_i {
public:
    llm_graph_input_attn_no_cache(const lm_hparams & hparams, const lm_cparams & cparams) :
        hparams(hparams),
        cparams(cparams) {
    }
    ~llm_graph_input_attn_no_cache() = default;

    void set_input(const lm_ubatch * ubatch) override;

    anet_tensor * get_kq_mask()     const { return self_kq_mask_cnv; }
    anet_tensor * get_kq_mask_swa() const { return self_kq_mask_swa_cnv; }

    // n_tokens == n_batch
    anet_tensor * self_kq_mask         = nullptr; // F32/F16 [n_tokens, n_batch/n_stream, 1, n_stream]
    anet_tensor * self_kq_mask_cnv     = nullptr; //         [n_tokens, n_batch/n_stream, 1, n_stream]
    anet_tensor * self_kq_mask_swa     = nullptr; // F32/F16 [n_tokens, n_batch/n_stream, 1, n_stream]
    anet_tensor * self_kq_mask_swa_cnv = nullptr; //         [n_tokens, n_batch/n_stream, 1, n_stream]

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

    anet_tensor * get_kq_mask() const { return self_kq_mask_cnv; }

    anet_tensor * self_k_idxs = nullptr; // I64 [n_batch]
    anet_tensor * self_v_idxs = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    anet_tensor * self_kq_mask     = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    anet_tensor * self_kq_mask_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]

    // note: assumes v_rot^2 == I
    anet_tensor * self_k_rot = nullptr;
    anet_tensor * self_v_rot = nullptr;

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

    anet_tensor * get_k_idxs() const { return self_k_idxs; }

    anet_tensor * get_kq_mask() const { return self_kq_mask_cnv; }

    anet_tensor * self_k_idxs = nullptr; // I64 [n_batch]

    anet_tensor * self_kq_mask     = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    anet_tensor * self_kq_mask_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]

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

    anet_tensor * get_k_idxs_mla() const { return self_k_idxs_mla; }
    anet_tensor * get_k_idxs_lid() const { return self_k_idxs_lid; }

    anet_tensor * get_kq_mask_mla() const { return self_kq_mask_mla_cnv; }
    anet_tensor * get_kq_mask_lid() const { return self_kq_mask_lid; }

    anet_tensor * self_k_idxs_mla = nullptr; // I64 [n_batch]
    anet_tensor * self_k_idxs_lid = nullptr; // I64 [n_batch]

    anet_tensor * self_kq_mask_mla     = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    anet_tensor * self_kq_mask_mla_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]
    anet_tensor * self_kq_mask_lid     = nullptr; // F32     [n_kv, n_batch/n_stream, 1, n_stream]
    anet_tensor * self_kq_mask_lid_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]

    anet_tensor * self_k_rot_lid = nullptr;

    const lm_hparams hparams;
    const lm_cparams cparams;

    const lm_kv_cache_dsa_context * mctx;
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

    anet_tensor * get_kq_mask()     const { return self_kq_mask_cnv; }
    anet_tensor * get_kq_mask_swa() const { return self_kq_mask_swa_cnv; }

    anet_tensor * self_k_idxs     = nullptr; // I64 [n_batch]
    anet_tensor * self_v_idxs     = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]
    anet_tensor * self_k_idxs_swa = nullptr; // I64 [n_batch]
    anet_tensor * self_v_idxs_swa = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    anet_tensor * self_kq_mask         = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    anet_tensor * self_kq_mask_cnv     = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]
    anet_tensor * self_kq_mask_swa     = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    anet_tensor * self_kq_mask_swa_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]

    anet_tensor * self_k_rot = nullptr;
    anet_tensor * self_v_rot = nullptr;

    anet_tensor * self_k_rot_swa = nullptr;
    anet_tensor * self_v_rot_swa = nullptr;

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
    anet_tensor * get_kq_mask() const { return self_kq_mask_cnv; }

    anet_tensor * self_k_idxs = nullptr; // I64 [n_batch]

    anet_tensor * self_kq_mask     = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    anet_tensor * self_kq_mask_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]

    anet_tensor * self_k_rot = nullptr;

    const lm_cparams cparams;

    const lm_kv_cache_dsv4_raw_context * mctx;
};

class llm_graph_input_dsv4 : public llm_graph_input_i {
public:
    struct comp_input {
        anet_tensor * state_pos        = nullptr; // I32 [n_state]
        anet_tensor * state_persist_src_idxs = nullptr; // I32 [n_state_persist]
        anet_tensor * state_persist_dst_idxs = nullptr; // I32 [n_state_persist]
        anet_tensor * state_read_idxs  = nullptr; // I32 [ratio*n_state_write]
        anet_tensor * state_write_idxs = nullptr; // I64 [n_state_write]
        anet_tensor * state_write_pos  = nullptr; // I32 [n_state_write]

        anet_tensor * kq_mask    = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]

        anet_tensor * k_rot      = nullptr;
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

    anet_tensor * get_kq_mask_cross() const { return cross_kq_mask_cnv; }

    anet_tensor * cross_kq_mask     = nullptr; // F32/F16 [n_outputs_enc, n_batch, 1, 1]
    anet_tensor * cross_kq_mask_cnv = nullptr; // F32/F16 [n_outputs_enc, n_batch, 1, 1]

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
    llm_arch arch = LLM_ARCH_UNKNOWN;

    lm_hparams hparams;
    lm_cparams cparams;

    lm_ubatch ubatch; // note: intentionally make a copy

    llm_graph_type gtype;

    anet_backend_sched_t sched;
    anet_backend_t backend_cpu;

    const lm_adapter_cvec     * cvec;
    const lm_adapter_loras    * loras;
    const lm_memory_context_i * mctx;
    const lm_cross            * cross;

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
            (
                (!ubatch.token && !other.ubatch.token) ||
                (!ubatch.embd  && !other.ubatch.embd)  ||
                (ubatch.token && other.ubatch.token && ubatch.embd && other.ubatch.embd)
            );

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
            arch  == other.arch  &&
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
    anet_tensor * get_h_nextn()     const { return t_h_nextn; }

    anet_tensor * get_layer_inp(int il) const { return t_layer_inp[il]; }

    anet_cgraph  * get_gf()  const { return gf; }
    anet_context * get_ctx() const { return ctx_compute.get(); }

    int64_t get_max_nodes() const;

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

    const std::vector<llm_graph_fused_node> & get_fused_nodes() const { return fused_nodes; }

    void set_params(const llm_graph_params & params);

    // important graph nodes
    anet_tensor * t_inp_tokens  = nullptr;
    anet_tensor * t_inp_embd    = nullptr; // [n_embd_inp, n_tokens]
    anet_tensor * t_logits      = nullptr;
    anet_tensor * t_embd        = nullptr;
    anet_tensor * t_embd_pooled = nullptr;
    anet_tensor * t_h_nextn     = nullptr; // [n_embd, n_outputs] hidden state before final output norm

    std::vector<anet_tensor *> t_layer_inp;

    std::map<lm_seq_id, anet_tensor *> t_sampled_logits;
    std::map<lm_seq_id, anet_tensor *> t_candidates;
    std::map<lm_seq_id, anet_tensor *> t_sampled;
    std::map<lm_seq_id, anet_tensor *> t_sampled_probs;

    std::vector<llm_graph_input_ptr> inputs;
    std::vector<llm_graph_fused_node> fused_nodes;

    anet_context_ptr ctx_compute;

    // memory buffers used to evaluate the model
    std::vector<uint8_t> buf_compute_meta;

    anet_cgraph * gf;

    int64_t max_nodes;

private:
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

struct llm_graph_context {
    const llm_arch arch;

    const lm_hparams & hparams;
    const lm_cparams & cparams;
    const lm_ubatch  & ubatch;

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

    std::map<lm_seq_id, lm_sampler *> samplers;

    const llm_graph_cb & cb_func;

    llm_graph_result * res;

    anet_context * ctx0 = nullptr;
    anet_cgraph  * gf   = nullptr;

    llm_graph_context(const llm_graph_params & params);
    virtual ~llm_graph_context() = default;

    void cb(anet_tensor * cur, const char * name, int il) const;

    //
    // common
    //

    anet_tensor * build_cvec(
             anet_tensor * cur,
                     int   il) const;

    // do mat_mul, while optionally apply lora and per-tensor scale
    anet_tensor * build_lora_mm(
              anet_tensor * w,
              anet_tensor * cur,
              anet_tensor * w_s = nullptr) const;

    // do mat_mul_id, while optionally apply lora and per-expert scale
    anet_tensor * build_lora_mm_id(
              anet_tensor * w,   // anet_tensor * as
              anet_tensor * cur, // anet_tensor * b
              anet_tensor * ids,
              anet_tensor * w_s = nullptr) const;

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

    anet_tensor * build_ffn(
             anet_tensor * cur,
             anet_tensor * up,
             anet_tensor * up_b,
             anet_tensor * up_s,
             anet_tensor * gate,
             anet_tensor * gate_b,
             anet_tensor * gate_s,
             anet_tensor * down,
             anet_tensor * down_b,
             anet_tensor * down_s,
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
             anet_tensor * up_exps_s = nullptr,
             anet_tensor * gate_exps_s = nullptr,
             anet_tensor * down_exps_s = nullptr,
             anet_tensor * selected_experts_in = nullptr) const;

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
             anet_tensor * up_exps_s = nullptr,
             anet_tensor * gate_exps_s = nullptr,
             anet_tensor * down_exps_s = nullptr,
             anet_tensor * selected_experts_in = nullptr) const;

    //
    // inputs
    //

    anet_tensor * build_inp_embd(anet_tensor * tok_embd) const;
    anet_tensor * build_inp_pos() const;
    anet_tensor * build_inp_attn_scale() const;
    anet_tensor * build_inp_out_ids() const;
    anet_tensor * build_inp_mean() const;
    anet_tensor * build_inp_cls() const;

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
            anet_tensor * v,       // [n_embd_head_v, n_head_v, n_tokens] (v_trans == false)
            anet_tensor * kq_b,
            anet_tensor * kq_mask,
            anet_tensor * sinks,   // [n_head_q]
            anet_tensor * v_mla,   // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_no_cache * build_attn_inp_no_cache() const;

    anet_tensor * build_attn(
            llm_graph_input_attn_no_cache * inp,
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * wo_s,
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
            anet_tensor * wo_s,
            anet_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            anet_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            anet_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            anet_tensor * kq_b,
            anet_tensor * sinks, // [n_head_q]
            anet_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v] // TODO: remove
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k  * build_attn_inp_k() const;

    anet_tensor * build_attn(
            llm_graph_input_attn_k * inp,
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * wo_s,
            anet_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            anet_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            anet_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            anet_tensor * kq_b,
            anet_tensor * sinks, // [n_head_q]
            anet_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k_dsa * build_attn_inp_k_dsa() const;

    anet_tensor * build_attn(
            llm_graph_input_attn_k_dsa * inp,
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * wo_s,
            anet_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            anet_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            anet_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            anet_tensor * kq_b,
            anet_tensor * sinks, // [n_head_q]
            anet_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
            anet_tensor * top_k, // [n_indexer_top_k, n_tokens]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_kv_iswa * build_attn_inp_kv_iswa() const;

    llm_graph_input_dsv4 * build_inp_dsv4() const;

    // note: if k_cur or v_cur are not provided, they will not be stored in the memory
    anet_tensor * build_attn(
            llm_graph_input_attn_kv_iswa * inp,
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * wo_s,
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
            anet_tensor * wo_s,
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
    anet_tensor * build_rs(
            anet_tensor * s,
            anet_tensor * state_copy_main,
            anet_tensor * state_copy_extra,
                int32_t   state_size,
                int32_t   n_seqs,
               uint32_t   n_rs,
               uint32_t   rs_head,
               uint32_t   rs_size,
                int32_t   rs_zero,
            const llm_graph_get_rows_fn & get_state_rows = anet_get_rows) const;

    llm_graph_input_rs * build_rs_inp() const;

    anet_tensor * build_rs(
            llm_graph_input_rs * inp,
            anet_tensor * s,
                int32_t   state_size,
                int32_t   n_seqs,
            const llm_graph_get_rows_fn & get_state_rows = anet_get_rows) const;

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
    // sampling (backend sampling)
    //

    void build_sampling() const;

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
