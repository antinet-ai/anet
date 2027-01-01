#pragma once

#include "lm-batch.h"
#include "lm-graph.h"
#include "lm-kv-cache.h"
#include "lm-memory.h"
#include "lm-memory-recurrent.h"

#include <memory>
#include <vector>

//
// lm_memory_hybrid
//

// utilizes instances of lm_memory_recurrent and lm_kv_cache to
//   support models where each layer may be either attention-based or recurrent

class lm_memory_hybrid : public lm_memory_i {
public:
    lm_memory_hybrid(
        const lm_model & model,
                     bool   no_alloc,
                            /* attn */
                anet_type   type_k,
                anet_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           lm_swa_type   swa_type,
                            /* recurrent */
                anet_type   type_r,
                anet_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn = nullptr,
    const layer_filter_cb & filter_recr = nullptr,
                            /* K/V of the sparse attention layers in a mapped file in this dir */
               const char * attn_mmap_dir = nullptr,
    const layer_filter_cb & filter_attn_mmap = nullptr);

    ~lm_memory_hybrid() = default;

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
    void state_read (lm_io_read_i  & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0)       override;

    //
    // lm_memory_hybrid specific API
    //

    lm_kv_cache * get_mem_attn() const;
    lm_memory_recurrent * get_mem_recr() const;

private:
    const lm_hparams & hparams;

    const std::unique_ptr<lm_kv_cache> mem_attn;
    const std::unique_ptr<lm_memory_recurrent> mem_recr;
};

class lm_memory_hybrid_context : public lm_memory_context_i {
public:
    using slot_info_vec_t = lm_kv_cache::slot_info_vec_t;

    // init failure
    explicit lm_memory_hybrid_context(lm_memory_status status);

    // init full
    explicit lm_memory_hybrid_context(lm_memory_hybrid * mem);

    // init update
    explicit lm_memory_hybrid_context(
        lm_memory_hybrid * mem,
              lm_context * lctx,
                       bool   optimize);

    // init success
    lm_memory_hybrid_context(
              lm_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<lm_ubatch>   ubatches);

    ~lm_memory_hybrid_context() = default;

    bool next()  override;
    bool apply() override;

    lm_memory_status  get_status() const override;
    const lm_ubatch & get_ubatch() const override;

    //
    // lm_memory_hybrid_context
    //

    const lm_kv_cache_context * get_attn() const;
    const lm_memory_recurrent_context * get_recr() const;

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<lm_ubatch> ubatches;

    const lm_memory_context_ptr ctx_attn;
    const lm_memory_context_ptr ctx_recr;

    const lm_memory_status status;
};
