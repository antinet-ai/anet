#pragma once

#include "lm-kv-cache.h"

#include <vector>

// lm_kv_cache_msa

// uses two instances of lm_kv_cache, one for K/V tensors, and one for the MSA indexer tensors
// both receive identical sequence operations and identical ubatches, so their cell layouts stay in synced.
// the context also exposes per-ubatch pos - cell translation maps populated from lm_kv_cells via
// lm_kv_cache::get_cells(), which the model graph uses to run MSA block selection in position space

class lm_kv_cache_msa : public lm_memory_i {
public:
    lm_kv_cache_msa(
            const lm_model & model,
                         bool   no_alloc,
                    anet_type   type_k,
                    anet_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               lm_swa_type   swa_type,
        const layer_filter_cb & filter,
        const layer_filter_cb & filter_idx,
        const  layer_reuse_cb & reuse);

    ~lm_kv_cache_msa() = default;

    // lm_memory_i

    lm_memory_context_ptr init_batch(
            lm_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    lm_memory_context_ptr init_full() override;

    lm_memory_context_ptr init_update(lm_context * lctx, bool optimize) override;

    bool get_can_shift() const override;
    bool get_can_cut() const override;

    void clear(bool data) override;

    bool seq_rm  (lm_seq_id seq_id,                              lm_pos p0, lm_pos p1) override;
    void seq_cp  (lm_seq_id seq_id_src, lm_seq_id seq_id_dst, lm_pos p0, lm_pos p1) override;
    void seq_keep(lm_seq_id seq_id)                                                          override;
    void seq_add (lm_seq_id seq_id,                              lm_pos p0, lm_pos p1, lm_pos shift) override;
    void seq_div (lm_seq_id seq_id,                              lm_pos p0, lm_pos p1, int d) override;

    lm_pos seq_pos_min(lm_seq_id seq_id) const override;
    lm_pos seq_pos_max(lm_seq_id seq_id) const override;

    std::map<anet_backend_buffer_type_t, size_t> memory_breakdown() const override;

    size_t host_size() const override;

    // state write/load

    void state_write(lm_io_write_i & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) const override;
    void state_read (lm_io_read_i  & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) override;

    // lm_kv_cache_msa specific API

    lm_kv_cache * get_base() const;
    lm_kv_cache * get_idx () const;

    uint32_t       get_n_seq_max() const { return n_seq_max; }
    uint32_t       get_n_swa()    const { return n_swa; }
    lm_swa_type get_swa_type() const { return swa_type; }

private:
    // keep the indexer KV cache hparams instance here as lm_kv_cache stores only a reference
    lm_hparams hparams_idx;

    const uint32_t n_stream  = 1;
    const uint32_t n_seq_max = 1;

    const uint32_t       n_swa    = 0;
    const lm_swa_type swa_type = LM_SWA_TYPE_NONE;

    std::unique_ptr<lm_kv_cache> kv_base;
    std::unique_ptr<lm_kv_cache> kv_idx;
};

class lm_kv_cache_msa_context : public lm_memory_context_i {
public:
    using slot_info_vec_t = lm_kv_cache::slot_info_vec_t;

    // used for errors
    lm_kv_cache_msa_context(lm_memory_status status);

    // used to create a full-cache context
    lm_kv_cache_msa_context(
            lm_kv_cache_msa * kv);

    // used to create an update context
    lm_kv_cache_msa_context(
            lm_kv_cache_msa * kv,
            lm_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    lm_kv_cache_msa_context(
            lm_kv_cache_msa * kv,
            slot_info_vec_t sinfos_base,
            slot_info_vec_t sinfos_idx,
            std::vector<lm_ubatch> ubatches);

    virtual ~lm_kv_cache_msa_context();

    // lm_memory_context_i

    bool next()  override;
    bool apply() override;

    lm_memory_status  get_status() const override;
    const lm_ubatch & get_ubatch() const override;

    // lm_kv_cache_msa_context specific API

    const lm_kv_cache_context * get_base() const;
    const lm_kv_cache_context * get_idx () const;

    // max position currently present in the cache plus one, padded MSA blocks are defined over token positions
    // so the block-selection tensors are sized by this value rather than by the number of cells
    uint32_t get_n_pos() const;

    // position <-> cell translation maps, populated from the base cache cells
    // the model graph relates cache contents to token positions only through these per ubatch inputs
    // value for empty or other-sequence cells is 0 so consumers must mask them
    void set_input_cell_pos(anet_tensor * dst, const lm_ubatch * ubatch, int32_t div) const;
    // positions without a cell map to cell 0, consumers must mask them assumes one sequence per stream
    void set_input_pos_slot(anet_tensor * dst, const lm_ubatch * ubatch) const;
    void set_input_pos_mask(anet_tensor * dst, const lm_ubatch * ubatch) const;

private:
    lm_kv_cache_msa * kv;

    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<lm_ubatch> ubatches;

    const lm_memory_context_ptr ctx_base;
    const lm_memory_context_ptr ctx_idx;

    const lm_memory_status status;
};
