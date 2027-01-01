#include "lm-kv-cache-dsa-iswa.h"

#include "lm-impl.h"
#include "lm-batch.h"
#include "lm-model.h"

#include <algorithm>
#include <cassert>

//
// lm_kv_cache_dsa_iswa
//

lm_kv_cache_dsa_iswa::lm_kv_cache_dsa_iswa(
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
    const layer_filter_cb & filter_mla,
    const layer_filter_cb & filter_lid,
    const  layer_reuse_cb & reuse,
               const char * mmap_dir,
    const layer_filter_cb & filter_mmap) : unified(unified) {

    const auto & hparams = model.hparams;

    // chain filters
    const layer_filter_cb filter_dsa = [&](int32_t il) {
        if (filter_mla && !filter_mla(il)) {
            return false;
        }

        return !hparams.is_swa(il);
    };

    const layer_filter_cb filter_swa = [&](int32_t il) {
        if (filter_mla && !filter_mla(il)) {
            return false;
        }

        return hparams.is_swa(il);
    };

    const uint32_t size_dsa = kv_size;

    // note: the SWA cache is always padded to 256 for performance
    uint32_t size_swa = ANET_PAD(std::min(size_dsa, hparams.n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256);

    // when using full-size SWA cache, we set the SWA cache size to be equal to the base cache size
    if (swa_full) {
        LM_LOG_WARN("%s: using full-size SWA cache (ref: %s)\n",
                __func__, "");

        size_swa = size_dsa;
    }

    LM_LOG_INFO("%s: creating DSA KV cache, size = %u cells\n", __func__, size_dsa);

    kv_dsa = std::make_unique<lm_kv_cache_dsa>(
            model, no_alloc, type_k, type_v,
            v_trans, offload, unified, size_dsa, n_seq_max,
            0, LM_SWA_TYPE_NONE, filter_dsa, filter_lid, reuse, mmap_dir, filter_mmap);

    LM_LOG_INFO("%s: creating SWA KV cache, size = %u cells\n", __func__, size_swa);

    kv_swa = std::make_unique<lm_kv_cache>(
            model, no_alloc, hparams, type_k, type_v,
            v_trans, offload, unified, size_swa, n_seq_max,
            hparams.n_swa, hparams.swa_type, nullptr, filter_swa, reuse, nullptr);
}

void lm_kv_cache_dsa_iswa::clear(bool data) {
    kv_dsa->clear(data);
    kv_swa->clear(data);
}

bool lm_kv_cache_dsa_iswa::seq_rm(lm_seq_id seq_id, lm_pos p0, lm_pos p1) {
    bool res = true;

    res = res & kv_dsa->seq_rm(seq_id, p0, p1);
    res = res & kv_swa->seq_rm(seq_id, p0, p1);

    return res;
}

void lm_kv_cache_dsa_iswa::seq_cp(lm_seq_id seq_id_src, lm_seq_id seq_id_dst, lm_pos p0, lm_pos p1) {
    kv_dsa->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_swa->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void lm_kv_cache_dsa_iswa::seq_keep(lm_seq_id seq_id) {
    kv_dsa->seq_keep(seq_id);
    kv_swa->seq_keep(seq_id);
}

void lm_kv_cache_dsa_iswa::seq_add(lm_seq_id seq_id, lm_pos p0, lm_pos p1, lm_pos shift) {
    kv_dsa->seq_add(seq_id, p0, p1, shift);
    kv_swa->seq_add(seq_id, p0, p1, shift);
}

void lm_kv_cache_dsa_iswa::seq_div(lm_seq_id seq_id, lm_pos p0, lm_pos p1, int d) {
    kv_dsa->seq_div(seq_id, p0, p1, d);
    kv_swa->seq_div(seq_id, p0, p1, d);
}

lm_pos lm_kv_cache_dsa_iswa::seq_pos_min(lm_seq_id seq_id) const {
    // the DSA cache is a superset of the SWA cache, so we can just check the SWA cache
    return kv_swa->seq_pos_min(seq_id);
}

lm_pos lm_kv_cache_dsa_iswa::seq_pos_max(lm_seq_id seq_id) const {
    return kv_swa->seq_pos_max(seq_id);
}

uint32_t lm_kv_cache_dsa_iswa::n_layers_in_file() const {
    return kv_dsa->n_layers_in_file() + kv_swa->n_layers_in_file();
}

size_t lm_kv_cache_dsa_iswa::host_size() const {
    return kv_dsa->host_size() + kv_swa->host_size();
}

std::map<anet_backend_buffer_type_t, size_t> lm_kv_cache_dsa_iswa::memory_breakdown() const {
    std::map<anet_backend_buffer_type_t, size_t> mb = kv_dsa->memory_breakdown();
    for (const auto & buft_size : kv_swa->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

lm_memory_context_ptr lm_kv_cache_dsa_iswa::init_batch(lm_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    ANET_UNUSED(embd_all);

    // first try simple split
    do {
        if (!unified) {
            // requires equal splits, so we skip the simple split
            break;
        }

        balloc.split_reset();

        std::vector<lm_ubatch> ubatches;
        while (true) {
            auto ubatch = balloc.split_simple(n_ubatch);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_mla = kv_dsa->get_mla()->prepare(ubatches);
        if (sinfos_mla.empty()) {
            break;
        }

        auto sinfos_lid = kv_dsa->get_lid()->prepare(ubatches);
        if (sinfos_lid.empty()) {
            break;
        }

        auto sinfos_swa = kv_swa->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        assert(sinfos_mla.size() == sinfos_swa.size());

        return std::make_unique<lm_kv_cache_dsa_iswa_context>(
                this, std::move(sinfos_mla), std::move(sinfos_lid), std::move(sinfos_swa), std::move(ubatches));
    } while (false);

    // if it fails, try equal split
    do {
        balloc.split_reset();

        std::vector<lm_ubatch> ubatches;
        while (true) {
            auto ubatch = balloc.split_equal(n_ubatch, !unified, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_mla = kv_dsa->get_mla()->prepare(ubatches);
        if (sinfos_mla.empty()) {
            break;
        }

        auto sinfos_lid = kv_dsa->get_lid()->prepare(ubatches);
        if (sinfos_lid.empty()) {
            break;
        }

        auto sinfos_swa = kv_swa->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        assert(sinfos_mla.size() == sinfos_swa.size());

        return std::make_unique<lm_kv_cache_dsa_iswa_context>(
                this, std::move(sinfos_mla), std::move(sinfos_lid), std::move(sinfos_swa), std::move(ubatches));
    } while (false);

    return std::make_unique<lm_kv_cache_dsa_iswa_context>(LM_MEMORY_STATUS_FAILED_PREPARE);
}

lm_memory_context_ptr lm_kv_cache_dsa_iswa::init_full() {
    return std::make_unique<lm_kv_cache_dsa_iswa_context>(this);
}

lm_memory_context_ptr lm_kv_cache_dsa_iswa::init_update(lm_context * lctx, bool optimize) {
    return std::make_unique<lm_kv_cache_dsa_iswa_context>(this, lctx, optimize);
}

bool lm_kv_cache_dsa_iswa::get_can_shift() const {
    return kv_dsa->get_can_shift() &&
           kv_swa->get_can_shift() &&
           kv_dsa->get_mla()->get_size() == kv_swa->get_size();
}

bool lm_kv_cache_dsa_iswa::get_can_cut() const {
    return kv_dsa->get_can_cut() && kv_swa->get_can_cut();
}

void lm_kv_cache_dsa_iswa::state_write(lm_io_write_i & io, lm_seq_id seq_id, lm_state_seq_flags flags) const {
    kv_dsa->state_write(io, seq_id, flags);
    kv_swa->state_write(io, seq_id, flags);
}

void lm_kv_cache_dsa_iswa::state_read(lm_io_read_i & io, lm_seq_id seq_id, lm_state_seq_flags flags) {
    kv_dsa->state_read(io, seq_id, flags);
    kv_swa->state_read(io, seq_id, flags);
}

lm_kv_cache_dsa * lm_kv_cache_dsa_iswa::get_dsa() const {
    return kv_dsa.get();
}

lm_kv_cache * lm_kv_cache_dsa_iswa::get_swa() const {
    return kv_swa.get();
}

//
// lm_kv_cache_dsa_iswa_context
//

lm_kv_cache_dsa_iswa_context::lm_kv_cache_dsa_iswa_context(lm_memory_status status) : status(status) {}

lm_kv_cache_dsa_iswa_context::lm_kv_cache_dsa_iswa_context(
        lm_kv_cache_dsa_iswa * kv) :
    ctx_dsa(kv->get_dsa()->init_full()),
    ctx_swa(kv->get_swa()->init_full()),
    status(lm_memory_status_combine(ctx_dsa->get_status(), ctx_swa->get_status())) {
}

lm_kv_cache_dsa_iswa_context::lm_kv_cache_dsa_iswa_context(
        lm_kv_cache_dsa_iswa * kv,
        lm_context * lctx,
        bool optimize) :
    ctx_dsa(kv->get_dsa()->init_update(lctx, optimize)),
    ctx_swa(kv->get_swa()->init_update(lctx, optimize)),
    status(lm_memory_status_combine(ctx_dsa->get_status(), ctx_swa->get_status())) {
}

lm_kv_cache_dsa_iswa_context::lm_kv_cache_dsa_iswa_context(
        lm_kv_cache_dsa_iswa * kv,
        slot_info_vec_t sinfos_mla,
        slot_info_vec_t sinfos_lid,
        slot_info_vec_t sinfos_swa,
        std::vector<lm_ubatch> ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_dsa(new lm_kv_cache_dsa_context(kv->get_dsa(), std::move(sinfos_mla), std::move(sinfos_lid), this->ubatches)),
    ctx_swa(new lm_kv_cache_context(kv->get_swa(), std::move(sinfos_swa), this->ubatches)),
    status(lm_memory_status_combine(ctx_dsa->get_status(), ctx_swa->get_status())) {
}

lm_kv_cache_dsa_iswa_context:: ~lm_kv_cache_dsa_iswa_context() = default;

bool lm_kv_cache_dsa_iswa_context::next() {
    assert(status == LM_MEMORY_STATUS_SUCCESS);

    ctx_dsa->next();
    ctx_swa->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool lm_kv_cache_dsa_iswa_context::apply() {
    assert(!lm_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_dsa->apply();
    res = res & ctx_swa->apply();

    return res;
}

lm_memory_status lm_kv_cache_dsa_iswa_context::get_status() const {
    return status;
}

const lm_ubatch & lm_kv_cache_dsa_iswa_context::get_ubatch() const {
    assert(status == LM_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

const lm_kv_cache_dsa_context * lm_kv_cache_dsa_iswa_context::get_dsa() const {
    assert(status == LM_MEMORY_STATUS_SUCCESS);

    return static_cast<const lm_kv_cache_dsa_context *>(ctx_dsa.get());
}

const lm_kv_cache_context * lm_kv_cache_dsa_iswa_context::get_swa() const {
    assert(status == LM_MEMORY_STATUS_SUCCESS);

    return static_cast<const lm_kv_cache_context *>(ctx_swa.get());
}
