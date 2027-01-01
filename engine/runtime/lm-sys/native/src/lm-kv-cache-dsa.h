#pragma once

#include "lm-kv-cache.h"

#include <vector>

//
// lm_kv_cache_dsa
//

// utilizes two instances of lm_kv_cache:
// - the first instance is for caching key tensors of the model,
// - the second instance is for caching lightning indexer key tensors

class lm_kv_cache_dsa : public lm_memory_i {
public:
    lm_kv_cache_dsa(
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
        const layer_filter_cb & filter_mla,
        const layer_filter_cb & filter_lid,
        const  layer_reuse_cb & reuse,
                 const char *   mmap_dir = nullptr,
        const layer_filter_cb & filter_mmap = nullptr);

    ~lm_kv_cache_dsa() = default;

    //
    // lm_memory_i
    //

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

    uint32_t n_layers_in_file() const override;

    // state write/load

    void state_write(lm_io_write_i & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) const override;
    void state_read (lm_io_read_i  & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) override;

    //
    // lm_kv_cache_dsa specific API
    //

    lm_kv_cache * get_mla() const;
    lm_kv_cache * get_lid() const;

private:
    // we keep indexer KV cache hparams instance here as lm_kv_cache stores only reference to it
    lm_hparams hparams_lid;
    const uint32_t n_stream  = 1;

    std::unique_ptr<lm_kv_cache> kv_mla;
    std::unique_ptr<lm_kv_cache> kv_lid;
};

class lm_kv_cache_dsa_context : public lm_memory_context_i {
public:
    using slot_info_vec_t = lm_kv_cache::slot_info_vec_t;

    // used for errors
    lm_kv_cache_dsa_context(lm_memory_status status);

    // used to create a full-cache context
    lm_kv_cache_dsa_context(
            lm_kv_cache_dsa * kv);

    // used to create an update context
    lm_kv_cache_dsa_context(
            lm_kv_cache_dsa * kv,
            lm_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    lm_kv_cache_dsa_context(
            lm_kv_cache_dsa * kv,
            slot_info_vec_t sinfos_base,
            slot_info_vec_t sinfos_ik,
            std::vector<lm_ubatch> ubatches);

    virtual ~lm_kv_cache_dsa_context();

    //
    // lm_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    lm_memory_status  get_status() const override;
    const lm_ubatch & get_ubatch() const override;

    //
    // lm_kv_cache_dsa_context specific API
    //

    const lm_kv_cache_context * get_mla() const;
    const lm_kv_cache_context * get_lid()  const;

private:
    //lm_kv_cache_dsa * kv;

    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<lm_ubatch> ubatches;

    const lm_memory_context_ptr ctx_mla;
    const lm_memory_context_ptr ctx_lid;

    const lm_memory_status status;
};
