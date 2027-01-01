#include "lm-kv-cache-dsa.h"

#include "lm-impl.h"
#include "lm-batch.h"
#include "lm-model.h"

#include <algorithm>
#include <cassert>
#include <numeric>

//
// lm_kv_cache_dsa
//

lm_kv_cache_dsa::lm_kv_cache_dsa(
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
               const char * mmap_dir,
    const layer_filter_cb & filter_mmap) :
    hparams_lid(model.hparams), n_stream(unified ? 1 : n_seq_max) {

    LM_LOG_INFO("%s: creating main KV cache, size = %u cells\n", __func__, kv_size);

    kv_mla = std::make_unique<lm_kv_cache>(
            model, no_alloc, model.hparams, type_k, type_v,
            v_trans, offload, unified, kv_size, n_seq_max,
            n_swa, swa_type, nullptr, filter_mla, reuse, nullptr,
            "", false, mmap_dir, filter_mmap);

    // we use lm_kv_cache for caching indexer keys
    // by hand-tweaking some hparams we fool it to create
    // indexer key cache tensors with correct dimensions

    // DSA lightning indexer uses MQA with single key head
    std::fill(hparams_lid.n_head_kv_arr.begin(), hparams_lid.n_head_kv_arr.end(), 1);
    hparams_lid.n_embd_head_k_full = model.hparams.indexer_head_size;

    // a pooled indexer (hy_v4_flash) caches the value and the gate of each token, the pooled key is built from them in the graph
    // the cached rows carry no position, the pooled key is rotated in the graph, so a K-shift must leave them alone
    if (model.hparams.indexer_kpool > 0) {
        hparams_lid.n_embd_head_k_full *= 2;
        std::fill(hparams_lid.rope_pattern.begin(), hparams_lid.rope_pattern.end(), 0);
    }

    // KV sharing applies to the MLA cache only, each indexer owns its keys
    std::iota(hparams_lid.kv_source_impl.begin(), hparams_lid.kv_source_impl.end(), 0);

    LM_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

    kv_lid = std::make_unique<lm_kv_cache>(
            model, no_alloc, hparams_lid, type_k, type_v,
            v_trans, offload, unified, kv_size, n_seq_max,
            n_swa, swa_type, nullptr, filter_lid, nullptr, nullptr, "", true);
}

void lm_kv_cache_dsa::clear(bool data) {
    kv_mla->clear(data);
    kv_lid->clear(data);
}

bool lm_kv_cache_dsa::seq_rm(lm_seq_id seq_id, lm_pos p0, lm_pos p1) {
    bool res = true;

    res = res & kv_mla->seq_rm(seq_id, p0, p1);
    res = res & kv_lid->seq_rm(seq_id, p0, p1);

    return res;
}

void lm_kv_cache_dsa::seq_cp(lm_seq_id seq_id_src, lm_seq_id seq_id_dst, lm_pos p0, lm_pos p1) {
    kv_mla->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_lid->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void lm_kv_cache_dsa::seq_keep(lm_seq_id seq_id) {
    kv_mla->seq_keep(seq_id);
    kv_lid->seq_keep(seq_id);
}

void lm_kv_cache_dsa::seq_add(lm_seq_id seq_id, lm_pos p0, lm_pos p1, lm_pos shift) {
    kv_mla->seq_add(seq_id, p0, p1, shift);
    kv_lid->seq_add(seq_id, p0, p1, shift);
}

void lm_kv_cache_dsa::seq_div(lm_seq_id seq_id, lm_pos p0, lm_pos p1, int d) {
    kv_mla->seq_div(seq_id, p0, p1, d);
    kv_lid->seq_div(seq_id, p0, p1, d);
}

lm_pos lm_kv_cache_dsa::seq_pos_min(lm_seq_id seq_id) const {
    return kv_mla->seq_pos_min(seq_id);
}

lm_pos lm_kv_cache_dsa::seq_pos_max(lm_seq_id seq_id) const {
    return kv_mla->seq_pos_max(seq_id);
}

uint32_t lm_kv_cache_dsa::n_layers_in_file() const {
    return get_mla()->n_layers_in_file();
}

size_t lm_kv_cache_dsa::host_size() const {
    return kv_mla->host_size() + kv_lid->host_size();
}

std::map<anet_backend_buffer_type_t, size_t> lm_kv_cache_dsa::memory_breakdown() const {
    std::map<anet_backend_buffer_type_t, size_t> mb = kv_mla->memory_breakdown();
    for (const auto & buft_size : kv_lid->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

lm_memory_context_ptr lm_kv_cache_dsa::init_batch(
            lm_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    ANET_UNUSED(embd_all);

    do {
        balloc.split_reset();

        std::vector<lm_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_mla = kv_mla->prepare(ubatches);
        if (sinfos_mla.empty()) {
            break;
        }

        auto sinfos_lid = kv_lid->prepare(ubatches);
        if (sinfos_lid.empty()) {
            break;
        }

        assert(sinfos_mla.size() == sinfos_lid.size());

        return std::make_unique<lm_kv_cache_dsa_context>(
                this, std::move(sinfos_mla), std::move(sinfos_lid), std::move(ubatches));
    } while (false);

    return std::make_unique<lm_kv_cache_dsa_context>(LM_MEMORY_STATUS_FAILED_PREPARE);
}

lm_memory_context_ptr lm_kv_cache_dsa::init_full() {
    return std::make_unique<lm_kv_cache_dsa_context>(this);
}

lm_memory_context_ptr lm_kv_cache_dsa::init_update(lm_context * lctx, bool optimize) {
    return std::make_unique<lm_kv_cache_dsa_context>(this, lctx, optimize);
}

bool lm_kv_cache_dsa::get_can_shift() const {
    return kv_mla->get_can_shift() &&
           kv_lid->get_can_shift() &&
           kv_mla->get_size() == kv_lid->get_size();
}

bool lm_kv_cache_dsa::get_can_cut() const {
    return kv_mla->get_can_cut() && kv_lid->get_can_cut();
}

void lm_kv_cache_dsa::state_write(lm_io_write_i & io, lm_seq_id seq_id, lm_state_seq_flags flags) const {
    kv_mla->state_write(io, seq_id, flags);
    kv_lid->state_write(io, seq_id, flags);
}

void lm_kv_cache_dsa::state_read(lm_io_read_i & io, lm_seq_id seq_id, lm_state_seq_flags flags) {
    kv_mla->state_read(io, seq_id, flags);

    try {
        kv_lid->state_read(io, seq_id, flags);
    } catch (...) {
        // the MLA part is already restored - undo it, so that a failed restore leaves nothing behind
        kv_mla->state_clear(seq_id);

        throw;
    }
}

lm_kv_cache * lm_kv_cache_dsa::get_mla() const {
    return kv_mla.get();
}

lm_kv_cache * lm_kv_cache_dsa::get_lid() const {
    return kv_lid.get();
}

//
// lm_kv_cache_dsa_context
//

lm_kv_cache_dsa_context::lm_kv_cache_dsa_context(lm_memory_status status) : status(status) {}

lm_kv_cache_dsa_context::lm_kv_cache_dsa_context(
        lm_kv_cache_dsa * kv) :
    ctx_mla(kv->get_mla()->init_full()),
    ctx_lid(kv->get_lid()->init_full()),
    status(lm_memory_status_combine(ctx_mla->get_status(), ctx_lid->get_status())) {
}

lm_kv_cache_dsa_context::lm_kv_cache_dsa_context(
        lm_kv_cache_dsa * kv,
        lm_context * lctx,
        bool optimize) :
    ctx_mla(kv->get_mla()->init_update(lctx, optimize)),
    ctx_lid(kv->get_lid()->init_update(lctx, optimize)),
    status(lm_memory_status_combine(ctx_mla->get_status(), ctx_lid->get_status())) {
}

lm_kv_cache_dsa_context::lm_kv_cache_dsa_context(
        lm_kv_cache_dsa * kv,
        slot_info_vec_t sinfos_mla,
        slot_info_vec_t sinfos_lid,
        std::vector<lm_ubatch> ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_mla(new lm_kv_cache_context(kv->get_mla(), std::move(sinfos_mla), this->ubatches)),
    ctx_lid(new lm_kv_cache_context(kv->get_lid(), std::move(sinfos_lid), this->ubatches)),
    status(lm_memory_status_combine(ctx_mla->get_status(), ctx_lid->get_status())) {
}

lm_kv_cache_dsa_context:: ~lm_kv_cache_dsa_context() = default;

bool lm_kv_cache_dsa_context::next() {
    assert(status == LM_MEMORY_STATUS_SUCCESS);

    ctx_mla->next();
    ctx_lid->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool lm_kv_cache_dsa_context::apply() {
    assert(!lm_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_mla->apply();
    res = res & ctx_lid->apply();

    return res;
}

lm_memory_status lm_kv_cache_dsa_context::get_status() const {
    return status;
}

const lm_ubatch & lm_kv_cache_dsa_context::get_ubatch() const {
    assert(status == LM_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

const lm_kv_cache_context * lm_kv_cache_dsa_context::get_mla() const {
    assert(status == LM_MEMORY_STATUS_SUCCESS);

    return static_cast<const lm_kv_cache_context *>(ctx_mla.get());
}

const lm_kv_cache_context * lm_kv_cache_dsa_context::get_lid()  const {
    assert(status == LM_MEMORY_STATUS_SUCCESS);

    return static_cast<const lm_kv_cache_context *>(ctx_lid.get());
}
