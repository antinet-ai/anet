#pragma once

#include "lm-kv-cache.h"
#include "lm-kv-cache-iswa.h"

#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

class lm_dsv4_comp_state {
public:
    using stream_copy_info = lm_kv_cache::stream_copy_info;

    stream_copy_info sc_info;

    lm_dsv4_comp_state(
            const lm_model & model,
                         bool   no_alloc,
                         bool   offload,
                         bool   unified,
                     uint32_t   n_seq_max,
                     uint32_t   ratio,
                     uint32_t   state_size,
                     uint32_t   n_embd_state,
                     uint32_t   n_rs_seq,
                   const char * name,
        const lm_memory_i::layer_filter_cb & filter);

    void clear(lm_seq_id seq_id, bool data);
    void seq_cp(lm_seq_id seq_id_src, lm_seq_id seq_id_dst);
    void apply_copies(const stream_copy_info & sc_info) const;

    uint32_t get_ratio()      const;
    bool     is_overlap()     const; // V4 CSA: state holds 2*ratio rows of 2x width
    uint32_t get_state_size() const;
    uint32_t get_n_stream()   const;
    uint32_t get_n_rs_seq()   const;
    uint32_t get_n_rows()     const;

    std::map<anet_backend_buffer_type_t, size_t> memory_breakdown() const;

    void state_write(lm_io_write_i & io, lm_seq_id seq_id, lm_state_seq_flags flags, const std::vector<uint32_t> & rs_idx) const;
    void state_read (lm_io_read_i  & io, lm_seq_id seq_id, lm_state_seq_flags flags);

    anet_tensor * get_kv       (anet_context * ctx, int32_t il) const;
    anet_tensor * get_score    (anet_context * ctx, int32_t il) const;
    anet_tensor * get_kv_all   (anet_context * ctx, int32_t il) const;
    anet_tensor * get_score_all(anet_context * ctx, int32_t il) const;

    anet_tensor * cpy_kv   (anet_context * ctx, anet_tensor * cur, anet_tensor * idxs, int32_t il) const;
    anet_tensor * cpy_score(anet_context * ctx, anet_tensor * cur, anet_tensor * idxs, int32_t il) const;

private:
    struct layer {
        uint32_t il;

        anet_tensor * kv;
        anet_tensor * score;

        std::vector<anet_tensor *> kv_stream;
        std::vector<anet_tensor *> score_stream;
    };

    const uint32_t ratio;
    const uint32_t state_size;
    const uint32_t n_embd_state;
    const uint32_t n_stream;
    const uint32_t n_rs_seq;

    lm_memory_bufs ctxs_bufs;

    std::vector<layer> layers;

    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;
};

//
// lm_kv_cache_dsv4
//

// DSV4 uses a normal raw/SWA token cache plus compressed K-only block caches.
// The compressed caches are storage only; DSV4-specific visibility and block
// planning are handled by lm_kv_cache_dsv4_context / llm_graph_input_dsv4.
// FIXME: currently the cache only supports non-unified mode even if unified flag is passed
// FIXME: we currently conflate token_pos and buffer contents. See

class lm_kv_cache_dsv4 : public lm_memory_i {
public:
    lm_kv_cache_dsv4(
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
                     uint32_t   n_rs_seq,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse);

    ~lm_kv_cache_dsv4() = default;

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

    void state_write(lm_io_write_i & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) const override;
    void state_read (lm_io_read_i  & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) override;

    //
    // lm_kv_cache_dsv4 specific API
    //

    lm_kv_cache_iswa * get_raw() const;
    lm_kv_cache      * get_csa() const;
    lm_kv_cache      * get_hca() const;
    lm_kv_cache      * get_lid() const;
    lm_dsv4_comp_state * get_csa_state() const;
    lm_dsv4_comp_state * get_hca_state() const;
    lm_dsv4_comp_state * get_lid_state() const;

    // layer whose compressed-KV storage `il` reads, -1 = no compressed KV
    int32_t get_comp_read_layer(int32_t il) const;

    uint32_t get_n_rs_seq() const;
    const std::vector<uint32_t> & get_rs_idx() const;
    void update_rs_for_ubatches(const std::vector<lm_ubatch> & ubatches);

    uint32_t get_n_seq_max() const;

    // copy the sources into their mirrors after a state read
    void refill_comp_mirrors();

private:
    lm_hparams hparams_raw;
    lm_hparams hparams_csa;
    lm_hparams hparams_hca;
    lm_hparams hparams_lid;

    const uint32_t n_seq_max;
    const uint32_t n_rs_seq;

    std::vector<uint32_t> rs_idx;

    // [n_seq_max] largest rollback whose snapshot the last ubatch of the seq wrote: snapshot d is
    // exact for d <= n tokens of the seq in that ubatch (d == n is the state before the ubatch)
    std::vector<uint32_t> rs_max;

    // [n_layer] storage layer -> layer whose rows it holds (itself, or the source of a mirror)
    std::vector<int32_t> comp_il_src;

    // [n_layer] layer -> layer whose compressed-KV storage it reads (itself, its V4.1 kv source or a mirror), -1 = none
    std::vector<int32_t> comp_read;

    bool comp_mirrors_stale = false;

    std::unique_ptr<lm_kv_cache_iswa> kv_raw;
    std::unique_ptr<lm_kv_cache>      kv_csa;
    std::unique_ptr<lm_kv_cache>      kv_hca;
    std::unique_ptr<lm_kv_cache>      kv_lid;
    std::unique_ptr<lm_dsv4_comp_state> csa_state;
    std::unique_ptr<lm_dsv4_comp_state> hca_state;
    std::unique_ptr<lm_dsv4_comp_state> lid_state;

    void clear_compressed(lm_seq_id seq_id, bool data);
};

// DSV4 raw attention only uses the SWA half of kv_raw. The base half is kept
// for generic ISWA bookkeeping, but it has no DSV4 layers to expose here.
class lm_kv_cache_dsv4_raw_context : public lm_memory_context_i {
public:
    using slot_info_vec_t = lm_kv_cache::slot_info_vec_t;

    lm_kv_cache_dsv4_raw_context(lm_kv_cache_iswa * kv);

    lm_kv_cache_dsv4_raw_context(
            lm_kv_cache_iswa * kv,
            lm_context * lctx,
            bool optimize);

    lm_kv_cache_dsv4_raw_context(
            lm_kv_cache_iswa * kv,
            slot_info_vec_t sinfos_base_write,
            slot_info_vec_t sinfos_swa_write,
            slot_info_vec_t sinfos_swa_read,
            std::vector<lm_ubatch> ubatches,
            std::vector<lm_ubatch> ubatches_write);

    bool next() override;
    bool apply() override;

    lm_memory_status get_status() const override;
    const lm_ubatch & get_ubatch() const override;

    uint32_t get_n_kv() const;
    uint32_t get_n_write() const;

    anet_tensor * get_k(anet_context * ctx, int32_t il) const;
    anet_tensor * cpy_k(anet_context * ctx, anet_tensor * k_cur, anet_tensor * k_idxs, int32_t il) const;

    anet_tensor * build_input_k_idxs(anet_context * ctx, const lm_ubatch & ubatch) const;
    std::vector<anet_tensor *> get_k_rot() const;

    void set_input_k_idxs(anet_tensor * dst) const;
    void set_input_attn_mask(const llm_attn_mask & attn_mask, const lm_ubatch * ubatch, bool causal_attn) const;

    // token history of the raw (window) cells, for host-side n-gram hashing (deepseek41 Engram)
    void get_prev_tokens(const lm_ubatch & ubatch, uint32_t n, std::vector<lm_token> & res) const;

    void get_cells_in_pos_range(lm_seq_id seq_id, lm_pos p0, lm_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const;

private:
    size_t i_next = 0;

    lm_kv_cache * kv_swa = nullptr;

    slot_info_vec_t sinfos_write;
    slot_info_vec_t sinfos_read;
    std::vector<lm_ubatch> ubatches;
    std::vector<lm_ubatch> ubatches_write;

    const lm_memory_context_ptr ctx_base_mem;
    const lm_memory_context_ptr ctx_swa_mem;

    uint32_t n_kv = 0;

    const lm_memory_status status;
};

// DSV4 compressed KV rows are graph outputs, not normal token KV writes.
// Keep a small context that exposes K tensors without generic apply() semantics.
class lm_kv_cache_dsv4_comp_context {
public:
    using slot_info_vec_t = lm_kv_cache::slot_info_vec_t;

    lm_kv_cache_dsv4_comp_context(lm_kv_cache * kv);

    lm_kv_cache_dsv4_comp_context(
            lm_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<lm_ubatch> ubatches);

    bool next();

    uint32_t get_n_kv() const;

    anet_tensor * get_k(anet_context * ctx, int32_t il) const;
    anet_tensor * cpy_k(anet_context * ctx, anet_tensor * k_cur, anet_tensor * k_idxs, int32_t il) const;

    std::vector<anet_tensor *> get_k_rot() const;

private:
    lm_kv_cache * kv;

    size_t i_cur = 0;
    slot_info_vec_t sinfos;
    std::vector<lm_ubatch> ubatches;

    uint32_t n_kv;
};

class lm_kv_cache_dsv4_context : public lm_memory_context_i {
public:
    using slot_info_vec_t = lm_kv_cache::slot_info_vec_t;
    using stream_copy_info = lm_kv_cache::stream_copy_info;

    struct comp_plan {
        // Per-ubatch recipe for updating compressor state, committing completed
        // compressed rows, and masking the compressed attention source.

        // APE row ids, i.e. pos % ratio, for the compressor-state updates.
        std::vector<int32_t> state_pos;

        // Current-ubatch source row ids and unique persistent-state
        // destination row ids for deterministic ring-state updates.
        std::vector<int32_t> state_persist_src_idxs;
        std::vector<int32_t> state_persist_dst_idxs;

        // Device-side rollback restore copies snapshot planes back to the
        // current compressor-state plane before the graph reads it.
        std::vector<int32_t> state_restore_src_idxs;
        std::vector<int32_t> state_restore_dst_idxs;

        // Device-side rollback snapshots copy rows from the graph-local
        // [persistent_state | current_ubatch_scratch] tensor into rollback
        // planes after the graph has computed current-token compressor state.
        std::vector<int32_t> state_snapshot_src_idxs;
        std::vector<int32_t> state_snapshot_dst_idxs;

        // Flattened source row ids used for state-backed commits. Source rows
        // index the graph-local [persistent_state | current_ubatch_scratch]
        // tensor. For overlapped compression the first half is previous rows
        // and the second half is current rows; a final synthetic zero/-inf row
        // may be addressed for the first block's previous half.
        std::vector<int32_t> state_read_idxs;

        // Final compressed-cache row ids written by state-backed commits.
        // A non-boundary CSA/LID decode step can target a masked scratch row.
        std::vector<int64_t> state_write_idxs;

        // RoPE positions for state-backed commits.
        std::vector<int32_t> state_write_pos;

        // Number of completed compressed rows visible for each query token.
        std::vector<int32_t> n_visible;

        // Number of streams used by the attention graph for this ubatch.
        int64_t n_stream = 1;

        // Graph-width for compressed rows. This can be larger than n_visible
        // so masked padding rows do not force a new graph at every CSA block.
        int64_t n_kv = 0;
    };

    lm_kv_cache_dsv4_context(lm_memory_status status);

    lm_kv_cache_dsv4_context(
            lm_kv_cache_dsv4 * kv);

    lm_kv_cache_dsv4_context(
            lm_kv_cache_dsv4 * kv,
            lm_context * lctx,
            bool optimize,
            stream_copy_info sc_info_csa,
            stream_copy_info sc_info_hca,
            stream_copy_info sc_info_lid);

    lm_kv_cache_dsv4_context(
            lm_kv_cache_dsv4 * kv,
            slot_info_vec_t sinfos_raw_base_write,
            slot_info_vec_t sinfos_raw_swa_write,
            slot_info_vec_t sinfos_raw_swa_read,
            std::vector<lm_ubatch> ubatches,
            std::vector<lm_ubatch> ubatches_raw);

    virtual ~lm_kv_cache_dsv4_context();

    //
    // lm_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    lm_memory_status  get_status() const override;
    const lm_ubatch & get_ubatch() const override;

    //
    // lm_kv_cache_dsv4_context specific API
    //

    const lm_kv_cache_dsv4_raw_context * get_raw() const;
    const lm_kv_cache_dsv4_comp_context * get_csa() const;
    const lm_kv_cache_dsv4_comp_context * get_hca() const;
    const lm_kv_cache_dsv4_comp_context * get_lid() const;
    const lm_dsv4_comp_state       * get_csa_state() const;
    const lm_dsv4_comp_state       * get_hca_state() const;
    const lm_dsv4_comp_state       * get_lid_state() const;

    const comp_plan & get_csa_plan() const;
    const comp_plan & get_hca_plan() const;
    const comp_plan & get_lid_plan() const;

    const comp_plan & get_csa_plan(const lm_ubatch & ubatch) const;
    const comp_plan & get_hca_plan(const lm_ubatch & ubatch) const;
    const comp_plan & get_lid_plan(const lm_ubatch & ubatch) const;

    const std::vector<lm_pos> & get_output_pos() const;
    const std::vector<lm_pos> & get_p_min() const;

    uint32_t get_n_rs_seq() const;

    int32_t get_comp_read_layer(int32_t il) const;

private:
    size_t i_next = 0;

    std::vector<lm_ubatch> ubatches;

    std::vector<comp_plan> plans_csa;
    std::vector<comp_plan> plans_hca;
    std::vector<comp_plan> plans_lid;

    const std::unique_ptr<lm_kv_cache_dsv4_raw_context> ctx_raw;
    const lm_memory_context_ptr ctx_csa_mem;
    const lm_memory_context_ptr ctx_hca_mem;
    const lm_memory_context_ptr ctx_lid_mem;

    const std::unique_ptr<lm_kv_cache_dsv4_comp_context> ctx_csa;
    const std::unique_ptr<lm_kv_cache_dsv4_comp_context> ctx_hca;
    const std::unique_ptr<lm_kv_cache_dsv4_comp_context> ctx_lid;

    lm_dsv4_comp_state * csa_state = nullptr;
    lm_dsv4_comp_state * hca_state = nullptr;
    lm_dsv4_comp_state * lid_state = nullptr;

    stream_copy_info sc_info_csa;
    stream_copy_info sc_info_hca;
    stream_copy_info sc_info_lid;

    bool reserve_plans = false;
    mutable comp_plan reserve_plan_csa;
    mutable comp_plan reserve_plan_hca;
    mutable comp_plan reserve_plan_lid;

    const lm_memory_status status;

    lm_kv_cache_dsv4 * kv = nullptr;

    std::vector<lm_pos> output_pos;
    std::vector<lm_pos> p_min;
};
