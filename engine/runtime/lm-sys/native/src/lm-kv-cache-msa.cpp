#include "lm-kv-cache-msa.h"

#include "lm-impl.h"
#include "lm-batch.h"
#include "lm-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>

// lm_kv_cache_msa

lm_kv_cache_msa::lm_kv_cache_msa(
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
    const  layer_reuse_cb & reuse) :
    hparams_idx(model.hparams),
    n_stream(unified ? 1 : n_seq_max), n_seq_max(n_seq_max),
    n_swa(n_swa), swa_type(swa_type) {

    LM_LOG_INFO("%s: creating main KV cache, size = %u cells\n", __func__, kv_size);

    kv_base = std::make_unique<lm_kv_cache>(
            model, no_alloc, model.hparams, type_k, type_v,
            v_trans, offload, unified, kv_size, n_seq_max,
            n_swa, swa_type, nullptr, filter, reuse, nullptr);

    // the MSA indexer uses a single key head per layer
    std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
    hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size;
    // the rope parameters are kept identical to the main cache

    LM_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

    kv_idx = std::make_unique<lm_kv_cache>(
            model, no_alloc, hparams_idx, type_k, type_v,
            v_trans, offload, unified, kv_size, n_seq_max,
            n_swa, swa_type, nullptr, filter_idx, reuse, nullptr);
}

void lm_kv_cache_msa::clear(bool data) {
    kv_base->clear(data);
    kv_idx ->clear(data);
}

bool lm_kv_cache_msa::seq_rm(lm_seq_id seq_id, lm_pos p0, lm_pos p1) {
    bool res = true;

    res = res & kv_base->seq_rm(seq_id, p0, p1);
    res = res & kv_idx ->seq_rm(seq_id, p0, p1);

    return res;
}

void lm_kv_cache_msa::seq_cp(lm_seq_id seq_id_src, lm_seq_id seq_id_dst, lm_pos p0, lm_pos p1) {
    kv_base->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_idx ->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void lm_kv_cache_msa::seq_keep(lm_seq_id seq_id) {
    kv_base->seq_keep(seq_id);
    kv_idx ->seq_keep(seq_id);
}

void lm_kv_cache_msa::seq_add(lm_seq_id seq_id, lm_pos p0, lm_pos p1, lm_pos shift) {
    kv_base->seq_add(seq_id, p0, p1, shift);
    kv_idx ->seq_add(seq_id, p0, p1, shift);
}

void lm_kv_cache_msa::seq_div(lm_seq_id seq_id, lm_pos p0, lm_pos p1, int d) {
    kv_base->seq_div(seq_id, p0, p1, d);
    kv_idx ->seq_div(seq_id, p0, p1, d);
}

lm_pos lm_kv_cache_msa::seq_pos_min(lm_seq_id seq_id) const {
    return kv_base->seq_pos_min(seq_id);
}

lm_pos lm_kv_cache_msa::seq_pos_max(lm_seq_id seq_id) const {
    return kv_base->seq_pos_max(seq_id);
}

size_t lm_kv_cache_msa::host_size() const {
    return kv_base->host_size() + kv_idx->host_size();
}

std::map<anet_backend_buffer_type_t, size_t> lm_kv_cache_msa::memory_breakdown() const {
    std::map<anet_backend_buffer_type_t, size_t> mb = kv_base->memory_breakdown();
    for (const auto & buft_size : kv_idx->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

lm_memory_context_ptr lm_kv_cache_msa::init_batch(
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

            ubatches.push_back(std::move(ubatch));
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_base = kv_base->prepare(ubatches);
        if (sinfos_base.empty()) {
            break;
        }

        auto sinfos_idx = kv_idx->prepare(ubatches);
        if (sinfos_idx.empty()) {
            break;
        }

        assert(sinfos_base.size() == sinfos_idx.size());

        return std::make_unique<lm_kv_cache_msa_context>(
                this, std::move(sinfos_base), std::move(sinfos_idx), std::move(ubatches));
    } while (false);

    return std::make_unique<lm_kv_cache_msa_context>(LM_MEMORY_STATUS_FAILED_PREPARE);
}

lm_memory_context_ptr lm_kv_cache_msa::init_full() {
    return std::make_unique<lm_kv_cache_msa_context>(this);
}

lm_memory_context_ptr lm_kv_cache_msa::init_update(lm_context * lctx, bool optimize) {
    return std::make_unique<lm_kv_cache_msa_context>(this, lctx, optimize);
}

bool lm_kv_cache_msa::get_can_shift() const {
    return kv_base->get_can_shift() &&
           kv_idx ->get_can_shift() &&
           kv_base->get_size() == kv_idx->get_size();
}

bool lm_kv_cache_msa::get_can_cut() const {
    return kv_base->get_can_cut() && kv_idx->get_can_cut();
}

void lm_kv_cache_msa::state_write(lm_io_write_i & io, lm_seq_id seq_id, lm_state_seq_flags flags) const {
    kv_base->state_write(io, seq_id, flags);
    kv_idx ->state_write(io, seq_id, flags);
}

void lm_kv_cache_msa::state_read(lm_io_read_i & io, lm_seq_id seq_id, lm_state_seq_flags flags) {
    kv_base->state_read(io, seq_id, flags);
    kv_idx ->state_read(io, seq_id, flags);
}

lm_kv_cache * lm_kv_cache_msa::get_base() const {
    return kv_base.get();
}

lm_kv_cache * lm_kv_cache_msa::get_idx() const {
    return kv_idx.get();
}

// lm_kv_cache_msa_context

lm_kv_cache_msa_context::lm_kv_cache_msa_context(lm_memory_status status) :
    kv(nullptr), status(status) {}

lm_kv_cache_msa_context::lm_kv_cache_msa_context(
        lm_kv_cache_msa * kv) :
    kv(kv),
    ctx_base(kv->get_base()->init_full()),
    ctx_idx (kv->get_idx ()->init_full()),
    status(lm_memory_status_combine(ctx_base->get_status(), ctx_idx->get_status())) {
}

lm_kv_cache_msa_context::lm_kv_cache_msa_context(
        lm_kv_cache_msa * kv,
        lm_context * lctx,
        bool optimize) :
    kv(kv),
    ctx_base(kv->get_base()->init_update(lctx, optimize)),
    ctx_idx (kv->get_idx ()->init_update(lctx, optimize)),
    status(lm_memory_status_combine(ctx_base->get_status(), ctx_idx->get_status())) {
}

lm_kv_cache_msa_context::lm_kv_cache_msa_context(
        lm_kv_cache_msa * kv,
        slot_info_vec_t sinfos_base,
        slot_info_vec_t sinfos_idx,
        std::vector<lm_ubatch> ubatches) :
    kv(kv),
    ubatches(std::move(ubatches)),
    // here we copy the ubatches. not sure if this is ideal
    ctx_base(new lm_kv_cache_context(kv->get_base(), std::move(sinfos_base), this->ubatches)),
    ctx_idx (new lm_kv_cache_context(kv->get_idx (), std::move(sinfos_idx),  this->ubatches)),
    status(lm_memory_status_combine(ctx_base->get_status(), ctx_idx->get_status())) {
}

lm_kv_cache_msa_context::~lm_kv_cache_msa_context() = default;

bool lm_kv_cache_msa_context::next() {
    assert(status == LM_MEMORY_STATUS_SUCCESS);

    ctx_base->next();
    ctx_idx ->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool lm_kv_cache_msa_context::apply() {
    assert(!lm_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_base->apply();
    res = res & ctx_idx ->apply();

    return res;
}

lm_memory_status lm_kv_cache_msa_context::get_status() const {
    return status;
}

const lm_ubatch & lm_kv_cache_msa_context::get_ubatch() const {
    assert(status == LM_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

const lm_kv_cache_context * lm_kv_cache_msa_context::get_base() const {
    assert(status == LM_MEMORY_STATUS_SUCCESS);

    return static_cast<const lm_kv_cache_context *>(ctx_base.get());
}

const lm_kv_cache_context * lm_kv_cache_msa_context::get_idx() const {
    assert(status == LM_MEMORY_STATUS_SUCCESS);

    return static_cast<const lm_kv_cache_context *>(ctx_idx.get());
}

uint32_t lm_kv_cache_msa_context::get_n_pos() const {
    // pad the value so that the graph remains constant across batches and can be reused
    const uint32_t n_pad = 256;

    lm_pos pos_max = -1;

    for (lm_seq_id seq_id = 0; seq_id < (lm_seq_id) kv->get_n_seq_max(); ++seq_id) {
        pos_max = std::max(pos_max, kv->seq_pos_max(seq_id));
    }

    return std::max(n_pad, ANET_PAD((uint32_t) (pos_max + 1), n_pad));
}

void lm_kv_cache_msa_context::set_input_cell_pos(anet_tensor * dst, const lm_ubatch * ubatch, int32_t div) const {
    ANET_ASSERT(anet_backend_buffer_is_host(dst->buffer));
    ANET_ASSERT(dst->type == ANET_TYPE_I32);
    ANET_ASSERT(div > 0);

    const int64_t n_tokens    = ubatch->n_tokens;
    const int64_t n_kv        = dst->ne[0];
    const int64_t n_stream_ub = dst->ne[1];

    ANET_ASSERT(n_tokens % n_stream_ub == 0);
    const int64_t n_tps = n_tokens/n_stream_ub;

    int32_t * data = (int32_t *) dst->data;

    for (int64_t s = 0; s < n_stream_ub; ++s) {
        const lm_seq_id seq_id = ubatch->seq_id[s*n_tps][0];

        const auto & cells = kv->get_base()->get_cells(seq_id);

        for (int64_t j = 0; j < n_kv; ++j) {
            // the value for empty or other-sequence cells is irrelevant as consumers mask them
            data[s*n_kv + j] =
                cells.is_empty(j) || !cells.seq_has(j, seq_id)
                    ? 0
                    : (int32_t) (cells.pos_get(j)/div);
        }
    }
}

void lm_kv_cache_msa_context::set_input_pos_slot(anet_tensor * dst, const lm_ubatch * ubatch) const {
    ANET_ASSERT(anet_backend_buffer_is_host(dst->buffer));
    ANET_ASSERT(dst->type == ANET_TYPE_I32 || dst->type == ANET_TYPE_F32);

    const int64_t n_tokens    = ubatch->n_tokens;
    const int64_t n_pos       = dst->ne[0];
    const int64_t n_stream_ub = dst->ne[1];

    ANET_ASSERT(n_tokens % n_stream_ub == 0);
    const int64_t n_tps = n_tokens/n_stream_ub;

    for (int64_t s = 0; s < n_stream_ub; ++s) {
        const lm_seq_id seq_id = ubatch->seq_id[s*n_tps][0];

        const auto & cells = kv->get_base()->get_cells(seq_id);

        std::vector<int32_t> map(n_pos, 0);

        for (uint32_t j = 0; j < cells.size(); ++j) {
            if (cells.is_empty(j) || !cells.seq_has(j, seq_id)) {
                continue;
            }

            const lm_pos p0 = cells.pos_get(j);

            if (p0 < 0 || p0 >= n_pos) {
                continue;
            }

            map[p0] = (int32_t) j;
        }

        if (dst->type == ANET_TYPE_I32) {
            int32_t * data = (int32_t *) dst->data + s*n_pos;
            std::copy(map.begin(), map.end(), data);
        } else {
            float * data = (float *) dst->data + s*n_pos;
            for (int64_t p = 0; p < n_pos; ++p) {
                data[p] = (float) map[p];
            }
        }
    }
}

void lm_kv_cache_msa_context::set_input_pos_mask(anet_tensor * dst, const lm_ubatch * ubatch) const {
    ANET_ASSERT(anet_backend_buffer_is_host(dst->buffer));
    ANET_ASSERT(dst->type == ANET_TYPE_F32);

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_pos    = dst->ne[0];

    ANET_ASSERT(dst->ne[1] == n_tokens);

    const uint32_t       n_swa    = kv->get_n_swa();
    const lm_swa_type swa_type = kv->get_swa_type();

    float * data = (float *) dst->data;

    std::fill(data, data + n_pos*n_tokens, -INFINITY);

    for (int64_t i = 0; i < n_tokens; ++i) {
        const lm_seq_id seq_id = ubatch->seq_id[i][0];

        const auto & cells = kv->get_base()->get_cells(seq_id);

        const lm_pos p1 = ubatch->pos[i];

        for (uint32_t j = 0; j < cells.size(); ++j) {
            if (cells.is_empty(j) || !cells.seq_has(j, seq_id)) {
                continue;
            }

            const lm_pos p0 = cells.pos_get(j);

            if (p0 < 0 || p0 >= n_pos) {
                continue;
            }

            // causal mask
            if (p0 > p1) {
                continue;
            }

            // apply SWA if any
            if (lm_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                continue;
            }

            data[i*n_pos + p0] = 0.0f;
        }
    }
}
