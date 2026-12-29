#pragma once

#include "lm-memory-hybrid.h"

#include <array>
#include <limits>
#include <memory>
#include <vector>

//
// lm_memory_hybrid_idx
//

// lm_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class lm_memory_hybrid_idx : public lm_memory_hybrid {
public:
    lm_memory_hybrid_idx(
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
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx,
                            /* K/V of the sparse attention layers in a mapped file in this dir */
               const char * attn_mmap_dir = nullptr,
    const layer_filter_cb & filter_attn_mmap = nullptr);

    // Defined out of line because kpool_layout is incomplete here.
    ~lm_memory_hybrid_idx();

    //
    // lm_memory_i
    //

    lm_memory_context_ptr init_batch(
            lm_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    lm_memory_context_ptr init_full() override;

    lm_memory_context_ptr init_update(lm_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (lm_seq_id seq_id,                              lm_pos p0, lm_pos p1) override;
    void seq_cp  (lm_seq_id seq_id_src, lm_seq_id seq_id_dst, lm_pos p0, lm_pos p1) override;
    void seq_keep(lm_seq_id seq_id)                                                          override;
    void seq_add (lm_seq_id seq_id,                              lm_pos p0, lm_pos p1, lm_pos shift) override;
    void seq_div (lm_seq_id seq_id,                              lm_pos p0, lm_pos p1, int d) override;

    std::map<anet_backend_buffer_type_t, size_t> memory_breakdown() const override;

    size_t host_size() const override;

    // state write/load

    void state_write(lm_io_write_i & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) const override;
    void state_read (lm_io_read_i  & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0)       override;

    //
    // lm_memory_hybrid_idx specific API
    //

    lm_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // The model's indexer pool size.
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // Whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of kpool consecutive positions.
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see mem_idx_stale.
    struct kpool_layout;

    const kpool_layout & kpool_layout_update();
    const kpool_layout & kpool_layout_get() const;

    // Most pools the layout can hold, the graph reserve is made for it.
    // A stream of N cells gives N / kpool pools while each cell has one sequence. Sequences that share cells
    // (seq_cp in a unified cache, tokens of several sequences) each list the shared pools: then it is per sequence.
    uint32_t kpool_n_max() const;

    // Set when kpool_n_max() grew: the context must reserve its worst-case graph again.
    bool kpool_reserve_stale() const { return kpool_stale; }
    void kpool_reserve_done() { kpool_stale = false; }

    // The pooled keys persist in the idx cache across batches. A sequence edit can regroup the pools
    // from some position on, which stales every pooled key at or after it. POS_CLEAN means none.
    using stale_pos_t = std::array<lm_pos, LM_MAX_SEQ>;

    static constexpr lm_pos POS_CLEAN = std::numeric_limits<lm_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

private:
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(lm_seq_id seq_id);

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // lm_kv_cache keeps a reference to what it is given
    lm_hparams hparams_idx;

    const std::unique_ptr<lm_kv_cache> mem_idx;

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(lm_seq_id seq_id, lm_pos p0);

    // the position an edit at p0 stales the sequence from
    lm_pos mem_idx_stale_pos(lm_seq_id seq_id, lm_pos p0) const;

    stale_pos_t mem_idx_stale = stale_pos_clean();

    // true when the sequences pass the pool bound of unshared cells with these ubatches, kpool_n_max() grows then
    bool kpool_shared_update(const std::vector<lm_ubatch> & ubatches);

    bool kpool_shared = false; // kpool_n_max() is per sequence
    bool kpool_stale  = false;
};

class lm_memory_hybrid_idx_context : public lm_memory_hybrid_context {
public:
    class kpool_access {
    public:
        anet_tensor * gather_key_gate(anet_tensor * idxs) const;
        anet_tensor * scatter_pooled(anet_tensor * values, anet_tensor * idxs) const;
        anet_tensor * gather_pooled(anet_tensor * idxs) const;

    private:
        friend class lm_memory_hybrid_idx_context;

        kpool_access(anet_context * ctx, anet_tensor * k, int64_t n_embd);

        anet_context * ctx;
        anet_tensor  * key_gate;
        anet_tensor  * pooled;
    };

    using slot_info_vec_t = lm_kv_cache::slot_info_vec_t;

    // used for errors
    explicit lm_memory_hybrid_idx_context(lm_memory_status status);

    // used to create a full-cache context
    explicit lm_memory_hybrid_idx_context(lm_memory_hybrid_idx * mem);

    // used to create an update context
    lm_memory_hybrid_idx_context(
            lm_memory_hybrid_idx * mem,
                      lm_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    lm_memory_hybrid_idx_context(
            lm_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<lm_ubatch>   ubatches);

    ~lm_memory_hybrid_idx_context(); // Defined out of line because kpool_state is incomplete here.

    //
    // lm_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    lm_memory_status get_status() const override;

    //
    // lm_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer
    const lm_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // glm5-next and qwen4exp, complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_n_kpool    () const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_new() const; // Pools to re-pool this ubatch, padded to a stable bound, never below 1.
    kpool_access get_kpool_access(anet_context * ctx, int32_t il, int64_t n_embd) const;
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys rotated at pooling time
    void set_input_kpool(anet_tensor * pool_cells, anet_tensor * pool_idxs, anet_tensor * pool_mask, anet_tensor * tail_idxs,
                         anet_tensor * sel_mask, anet_tensor * new_pool_idxs, anet_tensor * new_pool_rep,
                         const lm_ubatch * ubatch, anet_tensor * new_pool_pos = nullptr) const;

private:
    lm_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several cells can share a position
    const slot_info_vec_t sinfos_kpool;

    // null unless the model has an indexer
    const lm_memory_context_ptr ctx_idx;

    // update context only: the pool bound grew, see lm_memory_hybrid_idx::kpool_reserve_stale
    const bool reserve_stale = false;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // Which pools of the layout this ubatch must re-pool. The layout itself belongs to the memory.
    struct kpool_state;
    kpool_state kpool_build_sizes() const;
    void kpool_build_state(const lm_ubatch & ubatch);
    const kpool_state & kpool_cur() const;

    // unique_ptr because kpool_state is incomplete here.
    std::unique_ptr<kpool_state> kpool_st;

    // The ubatch kpool_st was built for, guards against reads before apply.
    size_t i_kpool = SIZE_MAX;

    // Whether this context tracks k-pool states.
    bool kpool_track() const;

    // Positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    lm_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = lm_memory_hybrid_idx::stale_pos_clean();
};
