#include "lm-memory.h"

#include "lm-ext.h"
#include "lm-io.h"

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

lm_memory_status lm_memory_status_combine(lm_memory_status s0, lm_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LM_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LM_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LM_MEMORY_STATUS_FAILED_PREPARE:
        case LM_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LM_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LM_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LM_MEMORY_STATUS_FAILED_PREPARE:
        case LM_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LM_MEMORY_STATUS_SUCCESS : LM_MEMORY_STATUS_NO_UPDATE;
}

bool lm_memory_status_is_fail(lm_memory_status status) {
    switch (status) {
        case LM_MEMORY_STATUS_SUCCESS:
        case LM_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LM_MEMORY_STATUS_FAILED_PREPARE:
        case LM_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

//
// lm_memory_bufs
//

anet_backend_buffer_ptr lm_memory_bufs::alloc_buf(anet_context * ctx, anet_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    anet_backend_buffer_ptr buf;
    if (no_alloc) {
        buf.reset(anet_backend_buft_alloc_buffer(buft, /*size =*/ 0)); // dummy buffer
        for (anet_tensor * t = anet_get_first_tensor(ctx); t != nullptr; t = anet_get_next_tensor(ctx, t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        buf.reset(anet_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer
    }
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    return buf;
}

anet_backend_buffer_t lm_memory_bufs::emplace(anet_context_ptr ctx, anet_backend_buffer_type_t buft, const char * name) {
    anet_backend_buffer_ptr buf = alloc_buf(ctx.get(), buft, no_alloc, name);

    // initialize the buffer to avoid NaNs in the padding
    anet_backend_buffer_clear(buf.get(), 0);

    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

std::map<anet_backend_buffer_type_t, size_t> lm_memory_bufs::memory_breakdown() const {
    std::map<anet_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : bufs) {
        anet_backend_buffer_type_t buft = anet_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            ANET_ASSERT(anet_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += anet_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += anet_backend_buffer_get_size(buf.get());
        }
    }
    return ret;
}

// collects the tensors that a state write visits, without keeping the data
struct lm_memory_tensors_writer : public lm_io_write_i {
    std::set<anet_tensor *> tensors;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(anet_tensor * tensor, size_t, size_t n) override {
        tensors.insert(tensor);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<anet_backend_buffer_t> lm_memory_get_buffers(const lm_memory_t mem) {
    std::set<anet_backend_buffer_t> buffers;
    for (anet_tensor * tensor : lm_memory_get_tensors(mem)) {
        buffers.insert(tensor->buffer);
    }

    return std::vector<anet_backend_buffer_t>(buffers.begin(), buffers.end());
}

std::vector<anet_tensor *> lm_memory_get_tensors(const lm_memory_t mem) {
    if (mem == nullptr) {
        return {};
    }

    lm_memory_tensors_writer writer;

    mem->state_write(writer);

    return std::vector<anet_tensor *>(writer.tensors.begin(), writer.tensors.end());
}
