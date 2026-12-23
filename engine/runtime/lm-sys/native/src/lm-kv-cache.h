#pragma once

#include "lm-batch.h"
#include "lm-graph.h"
#include "lm-kv-cells.h"
#include "lm-memory.h"

#include <unordered_map>
#include <vector>

struct lm_cparams;
struct lm_hparams;
struct lm_model;
struct lm_context;

//
// lm_kv_cache
//

class lm_kv_cache : public lm_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for anet_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<lm_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            ANET_ASSERT(idxs.size() == 1);
            ANET_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            ANET_ASSERT(idxs.size() == strm.size());
            ANET_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `lm_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct lm_memory_params`
    lm_kv_cache(
            const lm_model & model,
          const lm_hparams & hparams,
                    anet_type   type_k,
                    anet_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_pad,
                     uint32_t   n_swa,
               lm_swa_type   swa_type,
               lm_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share);

    ~lm_kv_cache() = default;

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

    void clear(bool data) override;

    bool seq_rm  (lm_seq_id seq_id,                              lm_pos p0, lm_pos p1) override;
    void seq_cp  (lm_seq_id seq_id_src, lm_seq_id seq_id_dst, lm_pos p0, lm_pos p1) override;
    void seq_keep(lm_seq_id seq_id)                                                          override;
    void seq_add (lm_seq_id seq_id,                              lm_pos p0, lm_pos p1, lm_pos shift) override;
    void seq_div (lm_seq_id seq_id,                              lm_pos p0, lm_pos p1, int d) override;

    lm_pos seq_pos_min(lm_seq_id seq_id) const override;
    lm_pos seq_pos_max(lm_seq_id seq_id) const override;

    std::map<anet_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(lm_io_write_i & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) const override;
    void state_read (lm_io_read_i  & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) override;

    //
    // lm_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_stream() const;

    bool get_has_shift() const;

    anet_type type_k() const;
    anet_type type_v() const;

    // false for latent attention, whose values are computed from the keys
    bool stores_v() const;

    bool rotates_k() const;
    bool rotates_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    anet_tensor * get_k_storage(int32_t il) const;

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // get views of the current state of the cache
    anet_tensor * get_k(anet_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    anet_tensor * get_v(anet_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    anet_tensor * get_k_idx(anet_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    // store k_cur and v_cur in the cache based on the provided head location
    anet_tensor * cpy_k(anet_context * ctx, anet_tensor * k_cur, anet_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    anet_tensor * cpy_v(anet_context * ctx, anet_tensor * v_cur, anet_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;
    anet_tensor * cpy_k_idx(anet_context * ctx, anet_tensor * k_idx_cur, anet_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<lm_ubatch> & ubatches);

    bool update(lm_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const lm_ubatch & ubatch, bool cont) const;

    // the cells of stream s of the slot that apply_ubatch() changes: those it writes, and
    // those it purges because their sequence loses a later position to the write
    std::vector<uint32_t> cells_changed_by(const slot_info & sinfo, uint32_t s) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const lm_ubatch & ubatch);

    //
    // input API
    //

    anet_tensor * build_input_k_idxs(anet_context * ctx, const lm_ubatch & ubatch) const;
    anet_tensor * build_input_v_idxs(anet_context * ctx, const lm_ubatch & ubatch) const;

    anet_tensor * build_input_k_rot(anet_context * ctx) const;
    anet_tensor * build_input_v_rot(anet_context * ctx) const;

    void set_input_k_idxs(anet_tensor * dst, const lm_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(anet_tensor * dst, const lm_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(anet_tensor * dst) const;

    void set_input_kq_mask   (anet_tensor * dst, const lm_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(anet_tensor * dst, const lm_ubatch * ubatch) const;

    void set_input_k_rot(anet_tensor * dst) const;
    void set_input_v_rot(anet_tensor * dst) const;

private:
    const lm_model & model;
    const lm_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        anet_tensor * k;
        anet_tensor * v;
        anet_tensor * k_idx;   // MSA single-head indexer keys, F32

        std::vector<anet_tensor *> k_stream;
        std::vector<anet_tensor *> v_stream;
        std::vector<anet_tensor *> k_idx_stream;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // required padding
    const uint32_t n_pad = 1;

    // SWA
    const uint32_t n_swa = 0;

    // env: LM_ATTN_ROT_DISABLE
    bool attn_rot_k = false;
    bool attn_rot_v = false;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // env: LM_KV_CACHE_DEBUG
    int debug = 0;

    // set when a k_idx (indexer) cache exists and the stream layout supports MSA (single seq, or one stream per seq)
    bool msa_strict_slots = false;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const lm_swa_type swa_type = LM_SWA_TYPE_NONE;

    // anet contexts for the KV cache along with the allocated backend buffers:
    std::vector<std::pair<anet_context_ptr, anet_backend_buffer_ptr>> ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    lm_kv_cache * other;

    std::shared_ptr<lm_kv_cells_vec> v_cells_impl;

    lm_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;
    size_t size_k_idx_bytes() const;

    anet_tensor * build_rope_shift(
            const lm_cparams & cparams,
                   anet_context * ctx,
                    anet_tensor * cur,
                    anet_tensor * shift,
                    anet_tensor * rot,
                    anet_tensor * factors,
                          float   freq_base,
                          float   freq_scale,
                       uint32_t   il) const;

    anet_cgraph * build_graph_shift(
               llm_graph_result * res,
                  lm_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(lm_io_write_i & io, const cell_ranges_t & cr, lm_seq_id seq_id = -1) const;
    void state_write_data(lm_io_write_i & io, const cell_ranges_t & cr) const;

    bool state_read_meta(lm_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, lm_seq_id dest_seq_id = -1);
    bool state_read_data(lm_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);
};

class lm_kv_cache_context : public lm_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = lm_kv_cache::slot_info_vec_t;
    using stream_copy_info = lm_kv_cache::stream_copy_info;

    // used for errors
    lm_kv_cache_context(lm_memory_status status);

    // used to create a full-cache context
    lm_kv_cache_context(
            lm_kv_cache * kv);

    // used to create an update context
    lm_kv_cache_context(
            lm_kv_cache * kv,
            lm_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    lm_kv_cache_context(
            lm_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<lm_ubatch> ubatches);

    virtual ~lm_kv_cache_context();

    //
    // lm_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    lm_memory_status  get_status() const override;
    const lm_ubatch & get_ubatch() const override;

    //
    // lm_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;

    anet_type type_k() const;
    anet_type type_v() const;

    // get views of the current state of the cache
    anet_tensor * get_k(anet_context * ctx, int32_t il) const;
    anet_tensor * get_v(anet_context * ctx, int32_t il) const;
    anet_tensor * get_k_idx(anet_context * ctx, int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    anet_tensor * cpy_k(anet_context * ctx, anet_tensor * k_cur, anet_tensor * k_idxs, int32_t il) const;
    anet_tensor * cpy_v(anet_context * ctx, anet_tensor * v_cur, anet_tensor * v_idxs, int32_t il) const;
    anet_tensor * cpy_k_idx(anet_context * ctx, anet_tensor * k_idx_cur, anet_tensor * k_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    anet_tensor * build_input_k_idxs(anet_context * ctx, const lm_ubatch & ubatch) const;
    anet_tensor * build_input_v_idxs(anet_context * ctx, const lm_ubatch & ubatch) const;

    anet_tensor * build_input_k_rot(anet_context * ctx) const;
    anet_tensor * build_input_v_rot(anet_context * ctx) const;

    void set_input_k_idxs(anet_tensor * dst, const lm_ubatch * ubatch) const;
    void set_input_v_idxs(anet_tensor * dst, const lm_ubatch * ubatch) const;

    void set_input_k_shift   (anet_tensor * dst) const;
    void set_input_kq_mask   (anet_tensor * dst, const lm_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(anet_tensor * dst, const lm_ubatch * ubatch) const;

    void set_input_k_rot(anet_tensor * dst) const;
    void set_input_v_rot(anet_tensor * dst) const;

private:
    lm_memory_status status;

    lm_kv_cache * kv;
    lm_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<lm_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;
};
