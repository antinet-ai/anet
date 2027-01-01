#pragma once

#include "lm-kv-cache.h"

#include <vector>

//
// lm_kv_cache_iswa
//

// utilizes two instances of lm_kv_cache
//   the first instance is for the non-SWA layers of the model and the second instance is for the SWA layers

class lm_kv_cache_iswa : public lm_memory_i {
public:
    lm_kv_cache_iswa(
            const lm_model & model,
                         bool   no_alloc,
                    anet_type   type_k,
                    anet_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   swa_full,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
               lm_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share);

    lm_kv_cache_iswa(
            const lm_model & model,
                         bool   no_alloc,
          const lm_hparams & hparams,
                    anet_type   type_k,
                    anet_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   swa_full,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
               lm_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share);

    ~lm_kv_cache_iswa() = default;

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

    // state write/load

    void state_write(lm_io_write_i & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) const override;
    void state_read (lm_io_read_i  & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) override;

    //
    // lm_kv_cache_iswa specific API
    //

    lm_kv_cache * get_base() const;
    lm_kv_cache * get_swa () const;

private:
    const bool unified;

    std::unique_ptr<lm_kv_cache> kv_base;
    std::unique_ptr<lm_kv_cache> kv_swa;
};

class lm_kv_cache_iswa_context : public lm_memory_context_i {
public:
    using slot_info_vec_t = lm_kv_cache::slot_info_vec_t;

    // used for errors
    lm_kv_cache_iswa_context(lm_memory_status status);

    // used to create a full-cache context
    lm_kv_cache_iswa_context(
            lm_kv_cache_iswa * kv);

    // used to create an update context
    lm_kv_cache_iswa_context(
            lm_kv_cache_iswa * kv,
            lm_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    lm_kv_cache_iswa_context(
            lm_kv_cache_iswa * kv,
            slot_info_vec_t sinfos_base,
            slot_info_vec_t sinfos_swa,
            std::vector<lm_ubatch> ubatches);

    virtual ~lm_kv_cache_iswa_context();

    //
    // lm_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    lm_memory_status  get_status() const override;
    const lm_ubatch & get_ubatch() const override;

    //
    // lm_kv_cache_iswa_context specific API
    //

    const lm_kv_cache_context * get_base() const;
    const lm_kv_cache_context * get_swa()  const;

private:
    //lm_kv_cache_iswa * kv;

    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<lm_ubatch> ubatches;

    const lm_memory_context_ptr ctx_base;
    const lm_memory_context_ptr ctx_swa;

    const lm_memory_status status;
};
