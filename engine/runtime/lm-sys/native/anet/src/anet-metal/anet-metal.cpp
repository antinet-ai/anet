#include "anet-metal.h"

#include "anet-impl.h"
#include "anet-backend-impl.h"

#include "anet-metal-device.h"
#include "anet-metal-fusion.h"
#include "anet-metal-context.h"
#include "anet-metal-ops.h"
#include "anet-metal-tuning.h"

#include <memory>
#include <mutex>
#include <string>

#define ANET_METAL_NAME "MTL"
#define ANET_METAL_MAX_DEVICES 16

// number of Metal devices
// note: can be overridden with ANET_METAL_DEVICES env to simulate virtual devices
static int g_devices = 1;

// forward declaration
static bool anet_backend_buffer_is_metal(anet_backend_buffer_t buffer);

////////////////////////////////////////////////////////////////////////////////
// backend interface
////////////////////////////////////////////////////////////////////////////////

// shared buffer

static void anet_backend_metal_buffer_shared_free_buffer(anet_backend_buffer_t buffer) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_free(ctx);
}

static void * anet_backend_metal_buffer_shared_get_base(anet_backend_buffer_t buffer) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(anet_metal_buffer_is_shared(ctx));

    return anet_metal_buffer_get_base(ctx);
}

static void anet_backend_metal_buffer_shared_memset_tensor(anet_backend_buffer_t buffer, anet_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_memset_tensor(ctx, tensor, value, offset, size);
}

static void anet_backend_metal_buffer_shared_set_tensor(anet_backend_buffer_t buffer, anet_tensor * tensor, const void * data, size_t offset, size_t size) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_set_tensor(ctx, tensor, data, offset, size);
}

static void anet_backend_metal_buffer_shared_get_tensor(anet_backend_buffer_t buffer, const anet_tensor * tensor, void * data, size_t offset, size_t size) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_get_tensor(ctx, tensor, data, offset, size);
}

static void anet_backend_metal_buffer_shared_set_tensor_n(anet_backend_buffer_t buffer, struct anet_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_set_tensor_n(ctx, tensors, data, offsets, sizes, n_tensors);
}

static void anet_backend_metal_buffer_shared_get_tensor_n(anet_backend_buffer_t buffer, const struct anet_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_get_tensor_n(ctx, tensors, data, offsets, sizes, n_tensors);
}

static bool anet_backend_metal_buffer_shared_cpy_tensor(anet_backend_buffer_t buffer, const anet_tensor * src, anet_tensor * dst) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(anet_metal_buffer_is_shared(ctx));

    if (!anet_backend_buffer_is_metal(src->buffer)) {
        return false;
    }

    return anet_metal_buffer_cpy_tensor(ctx, src, dst);
}

static bool anet_backend_metal_buffer_shared_cpy_tensor_n(anet_backend_buffer_t buffer, const struct anet_tensor * const * srcs, struct anet_tensor * const * dsts, size_t n_tensors) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(anet_metal_buffer_is_shared(ctx));

    for (size_t i = 0; i < n_tensors; ++i) {
        if (!anet_backend_buffer_is_metal(srcs[i]->buffer)) {
            return false;
        }
    }

    return anet_metal_buffer_cpy_tensor_n(ctx, srcs, dsts, n_tensors);
}

static void anet_backend_metal_buffer_shared_clear(anet_backend_buffer_t buffer, uint8_t value) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_clear(ctx, value);
}

static anet_backend_buffer_i anet_backend_metal_buffer_shared_i = {
    /* .free_buffer   = */ anet_backend_metal_buffer_shared_free_buffer,
    /* .get_base      = */ anet_backend_metal_buffer_shared_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ anet_backend_metal_buffer_shared_memset_tensor,
    /* .set_tensor    = */ anet_backend_metal_buffer_shared_set_tensor,
    /* .get_tensor    = */ anet_backend_metal_buffer_shared_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ anet_backend_metal_buffer_shared_cpy_tensor,
    /* .clear         = */ anet_backend_metal_buffer_shared_clear,
    /* .reset         = */ NULL,
    /* .set_tensor_n  = */ anet_backend_metal_buffer_shared_set_tensor_n,
    /* .get_tensor_n  = */ anet_backend_metal_buffer_shared_get_tensor_n,
    /* .cpy_tensor_n  = */ anet_backend_metal_buffer_shared_cpy_tensor_n,
};

// private buffer

static void anet_backend_metal_buffer_private_free_buffer(anet_backend_buffer_t buffer) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(!anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_free(ctx);
}

static void * anet_backend_metal_buffer_private_get_base(anet_backend_buffer_t buffer) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(!anet_metal_buffer_is_shared(ctx));

    return anet_metal_buffer_get_base(ctx);
}

static void anet_backend_metal_buffer_private_memset_tensor(anet_backend_buffer_t buffer, anet_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(!anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_memset_tensor(ctx, tensor, value, offset, size);
}

static void anet_backend_metal_buffer_private_set_tensor(anet_backend_buffer_t buffer, anet_tensor * tensor, const void * data, size_t offset, size_t size) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(!anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_set_tensor(ctx, tensor, data, offset, size);
}

static void anet_backend_metal_buffer_private_get_tensor(anet_backend_buffer_t buffer, const anet_tensor * tensor, void * data, size_t offset, size_t size) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(!anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_get_tensor(ctx, tensor, data, offset, size);
}

static void anet_backend_metal_buffer_private_set_tensor_n(anet_backend_buffer_t buffer, struct anet_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(!anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_set_tensor_n(ctx, tensors, data, offsets, sizes, n_tensors);
}

static void anet_backend_metal_buffer_private_get_tensor_n(anet_backend_buffer_t buffer, const struct anet_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(!anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_get_tensor_n(ctx, tensors, data, offsets, sizes, n_tensors);
}

static bool anet_backend_metal_buffer_private_cpy_tensor(anet_backend_buffer_t buffer, const anet_tensor * src, anet_tensor * dst) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(!anet_metal_buffer_is_shared(ctx));

    if (!anet_backend_buffer_is_metal(src->buffer)) {
        return false;
    }

    return anet_metal_buffer_cpy_tensor(ctx, src, dst);
}

static bool anet_backend_metal_buffer_private_cpy_tensor_n(anet_backend_buffer_t buffer, const struct anet_tensor * const * srcs, struct anet_tensor * const * dsts, size_t n_tensors) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(!anet_metal_buffer_is_shared(ctx));

    for (size_t i = 0; i < n_tensors; ++i) {
        if (!anet_backend_buffer_is_metal(srcs[i]->buffer)) {
            return false;
        }
    }

    return anet_metal_buffer_cpy_tensor_n(ctx, srcs, dsts, n_tensors);
}

static void anet_backend_metal_buffer_private_clear(anet_backend_buffer_t buffer, uint8_t value) {
    anet_metal_buffer_t ctx = (anet_metal_buffer_t)buffer->context;

    ANET_ASSERT(!anet_metal_buffer_is_shared(ctx));

    anet_metal_buffer_clear(ctx, value);
}

static anet_backend_buffer_i anet_backend_metal_buffer_private_i = {
    /* .free_buffer   = */ anet_backend_metal_buffer_private_free_buffer,
    /* .get_base      = */ anet_backend_metal_buffer_private_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ anet_backend_metal_buffer_private_memset_tensor,
    /* .set_tensor    = */ anet_backend_metal_buffer_private_set_tensor,
    /* .get_tensor    = */ anet_backend_metal_buffer_private_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ anet_backend_metal_buffer_private_cpy_tensor,
    /* .clear         = */ anet_backend_metal_buffer_private_clear,
    /* .reset         = */ NULL,
    /* .set_tensor_n  = */ anet_backend_metal_buffer_private_set_tensor_n,
    /* .get_tensor_n  = */ anet_backend_metal_buffer_private_get_tensor_n,
    /* .cpy_tensor_n  = */ anet_backend_metal_buffer_private_cpy_tensor_n,
};

static bool anet_backend_buffer_is_metal(anet_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == anet_backend_metal_buffer_shared_free_buffer ||
           buffer->iface.free_buffer == anet_backend_metal_buffer_private_free_buffer;
}

//
// buffer types
//

struct anet_backend_metal_buffer_type {
    int device;
    std::string name;
};

struct anet_backend_metal_buffer_type_deleter {
    void operator()(anet_backend_metal_buffer_type * ctx) const {
        delete ctx;
    }
};

typedef std::unique_ptr<anet_backend_metal_buffer_type, anet_backend_metal_buffer_type_deleter> anet_backend_metal_buffer_type_ptr;

// common method for allocating shread or private Metal buffers
static anet_backend_buffer_t anet_backend_metal_buffer_type_alloc_buffer(anet_backend_buffer_type_t buft, size_t size, bool shared) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)buft->device->context;
    anet_metal_buffer_t res = anet_metal_buffer_init(ctx_dev, size, shared);

    if (res == NULL) {
        ANET_LOG_ERROR("%s: failed to allocate Metal buffer of %zu bytes (out of memory)\n", __func__, size);
        return NULL;
    }

    anet_backend_buffer_i buf_i = anet_metal_buffer_is_shared(res)
        ? anet_backend_metal_buffer_shared_i
        : anet_backend_metal_buffer_private_i;

    return anet_backend_buffer_init(buft, buf_i, res, size);
}

static size_t anet_backend_metal_buffer_type_get_alloc_size(anet_backend_buffer_type_t buft, const anet_tensor * tensor) {
    size_t res = anet_nbytes(tensor);

    // some operations require additional memory for fleeting data:
    switch (tensor->op) {
        case ANET_OP_MUL_MAT_ID:
            {
                res += anet_metal_op_mul_mat_id_extra_tpe(tensor);
                res += anet_metal_op_mul_mat_id_extra_ids(tensor);
            } break;
        case ANET_OP_FLASH_ATTN_EXT:
            {
                res += anet_metal_op_flash_attn_ext_extra_pad(tensor);
                res += anet_metal_op_flash_attn_ext_extra_blk(tensor);
                res += anet_metal_op_flash_attn_ext_extra_tmp(tensor);
                res += anet_metal_op_flash_attn_ext_extra_kv_f16(tensor);
                res += anet_metal_op_flash_attn_ext_extra_idx(tensor);
                res += anet_metal_op_flash_attn_ext_extra_rows(tensor);
            } break;
        case ANET_OP_CUMSUM:
        case ANET_OP_ARGSORT:
            {
                res *= 2;
            } break;
        case ANET_OP_TOP_K:
            {
                res += anet_metal_op_top_k_extra(tensor);
            } break;
        case ANET_OP_CONV_2D:
            {
                res += anet_metal_op_conv_2d_extra_tmp(tensor);
            } break;
        case ANET_OP_ARGMAX:
            {
                res += anet_metal_op_argmax_extra(tensor);
            } break;
        default:
            break;
    }

    return res;

    ANET_UNUSED(buft);
}

// default (shared) buffer type

static const char * anet_backend_metal_buffer_type_shared_get_name(anet_backend_buffer_type_t buft) {
    anet_backend_metal_buffer_type * ctx = (anet_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static anet_backend_buffer_t anet_backend_metal_buffer_type_shared_alloc_buffer(anet_backend_buffer_type_t buft, size_t size) {
    return anet_backend_metal_buffer_type_alloc_buffer(buft, size, true);
}

static size_t anet_backend_metal_buffer_type_shared_get_alignment(anet_backend_buffer_type_t buft) {
    return 32;

    ANET_UNUSED(buft);
}

static size_t anet_backend_metal_buffer_type_shared_get_max_size(anet_backend_buffer_type_t buft) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)buft->device->context;

    return anet_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t anet_backend_metal_buffer_type_shared_get_alloc_size(anet_backend_buffer_type_t buft, const anet_tensor * tensor) {
    return anet_backend_metal_buffer_type_get_alloc_size(buft, tensor);
}

static bool anet_backend_metal_buffer_type_shared_is_host(anet_backend_buffer_type_t buft) {
    return false;

    ANET_UNUSED(buft);
}

static anet_backend_buffer_type_t anet_backend_metal_buffer_type_shared(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<anet_backend_buffer_type> bufts;
    static std::vector<anet_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            anet_backend_metal_buffer_type * raw_ctx =
                new anet_backend_metal_buffer_type {
                    /* .device = */ i,
                    /* .name   = */ ANET_METAL_NAME + std::to_string(i),
                };
            ctxs.emplace_back(raw_ctx);

            anet_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name            = */ anet_backend_metal_buffer_type_shared_get_name,
                    /* .alloc_buffer        = */ anet_backend_metal_buffer_type_shared_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ anet_backend_metal_buffer_type_shared_get_alignment,
                    /* .get_max_size        = */ anet_backend_metal_buffer_type_shared_get_max_size,
                    /* .get_alloc_size      = */ anet_backend_metal_buffer_type_shared_get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ anet_backend_metal_buffer_type_shared_is_host,
                },
                /* .device  = */ anet_backend_reg_dev_get(anet_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// default (private) buffer type

static const char * anet_backend_metal_buffer_type_private_get_name(anet_backend_buffer_type_t buft) {
    anet_backend_metal_buffer_type * ctx = (anet_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static anet_backend_buffer_t anet_backend_metal_buffer_type_private_alloc_buffer(anet_backend_buffer_type_t buft, size_t size) {
    return anet_backend_metal_buffer_type_alloc_buffer(buft, size, false);
}

static size_t anet_backend_metal_buffer_type_private_get_alignment(anet_backend_buffer_type_t buft) {
    return 32;

    ANET_UNUSED(buft);
}

static size_t anet_backend_metal_buffer_type_private_get_max_size(anet_backend_buffer_type_t buft) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)buft->device->context;

    return anet_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t anet_backend_metal_buffer_type_private_get_alloc_size(anet_backend_buffer_type_t buft, const anet_tensor * tensor) {
    return anet_backend_metal_buffer_type_get_alloc_size(buft, tensor);
}

static bool anet_backend_metal_buffer_type_private_is_host(anet_backend_buffer_type_t buft) {
    return false;

    ANET_UNUSED(buft);
}

static anet_backend_buffer_type_t anet_backend_metal_buffer_type_private(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<anet_backend_buffer_type> bufts;
    static std::vector<anet_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            anet_backend_metal_buffer_type * raw_ctx = new anet_backend_metal_buffer_type{
                /* .device = */ i,
                /* .name   = */ ANET_METAL_NAME + std::to_string(i) + "_Private"
            };
            ctxs.emplace_back(raw_ctx);

            anet_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name            = */ anet_backend_metal_buffer_type_private_get_name,
                    /* .alloc_buffer        = */ anet_backend_metal_buffer_type_private_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ anet_backend_metal_buffer_type_private_get_alignment,
                    /* .get_max_size        = */ anet_backend_metal_buffer_type_private_get_max_size,
                    /* .get_alloc_size      = */ anet_backend_metal_buffer_type_private_get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ anet_backend_metal_buffer_type_private_is_host,
                },
                /* .device  = */ anet_backend_reg_dev_get(anet_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// mapped buffer type

static const char * anet_backend_metal_buffer_type_mapped_get_name(anet_backend_buffer_type_t buft) {
    anet_backend_metal_buffer_type * ctx = (anet_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static anet_backend_buffer_t anet_backend_metal_buffer_type_mapped_alloc_buffer(anet_backend_buffer_type_t buft, size_t size) {
    // for mapped buffers, prefer shared memory
    return anet_backend_metal_buffer_type_alloc_buffer(buft, size, true);
}

static size_t anet_backend_metal_buffer_type_mapped_get_alignment(anet_backend_buffer_type_t buft) {
    return 32;

    ANET_UNUSED(buft);
}

static size_t anet_backend_metal_buffer_type_mapped_get_max_size(anet_backend_buffer_type_t buft) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)buft->device->context;

    return anet_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t anet_backend_metal_buffer_type_mapped_get_alloc_size(anet_backend_buffer_type_t buft, const anet_tensor * tensor) {
    return anet_backend_metal_buffer_type_get_alloc_size(buft, tensor);
}

static bool anet_backend_metal_buffer_type_mapped_is_host(anet_backend_buffer_type_t buft) {
    return false;

    ANET_UNUSED(buft);
}

static anet_backend_buffer_type_t anet_backend_metal_buffer_type_mapped(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<anet_backend_buffer_type> bufts;
    static std::vector<anet_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            anet_backend_metal_buffer_type * raw_ctx = new anet_backend_metal_buffer_type{
                /* .device = */ i,
                /* .name   = */ ANET_METAL_NAME + std::to_string(i) + "_Mapped"
            };
            ctxs.emplace_back(raw_ctx);

            // note: not obvious, but this buffer type still needs to implement .alloc_buffer:
            anet_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name            = */ anet_backend_metal_buffer_type_mapped_get_name,
                    /* .alloc_buffer        = */ anet_backend_metal_buffer_type_mapped_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ anet_backend_metal_buffer_type_mapped_get_alignment,
                    /* .get_max_size        = */ anet_backend_metal_buffer_type_mapped_get_max_size,
                    /* .get_alloc_size      = */ anet_backend_metal_buffer_type_mapped_get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ anet_backend_metal_buffer_type_mapped_is_host,
                },
                /* .device  = */ anet_backend_reg_dev_get(anet_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// backend

static const char * anet_backend_metal_name(anet_backend_t backend) {
    anet_metal_t ctx = (anet_metal_t)backend->context;

    return anet_metal_get_name(ctx);
}

static void anet_backend_metal_free(anet_backend_t backend) {
    anet_metal_t ctx = (anet_metal_t)backend->context;

    // wait for any ongoing async operations to finish
    anet_metal_synchronize(ctx);

    anet_metal_free(ctx);

    free(backend);
}

static void anet_backend_metal_synchronize(anet_backend_t backend) {
    anet_metal_t ctx = (anet_metal_t)backend->context;

    anet_metal_synchronize(ctx);
}

static void anet_backend_metal_set_tensor_async(anet_backend_t backend, anet_tensor * tensor, const void * data, size_t offset, size_t size) {
    anet_metal_t ctx = (anet_metal_t)backend->context;

    anet_metal_set_tensor_async(ctx, tensor, data, offset, size);
}

static void anet_backend_metal_get_tensor_async(anet_backend_t backend, const anet_tensor * tensor, void * data, size_t offset, size_t size) {
    anet_metal_t ctx = (anet_metal_t)backend->context;

    anet_metal_get_tensor_async(ctx, tensor, data, offset, size);
}

static bool anet_backend_metal_cpy_tensor_async(anet_backend_t backend_src, anet_backend_t backend_dst, const anet_tensor * src, anet_tensor * dst) {
    if (!anet_backend_is_metal(backend_src) || !anet_backend_is_metal(backend_dst)) {
        return false;
    }

    if (!anet_backend_buffer_is_metal(src->buffer) || !anet_backend_buffer_is_metal(dst->buffer)) {
        return false;
    }

    anet_metal_t ctx_src = (anet_metal_t)backend_src->context;
    anet_metal_t ctx_dst = (anet_metal_t)backend_dst->context;

    //anet_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    //anet_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    //anet_metal_buffer_t buf_ctx_src = (anet_metal_buffer_t)buf_src->context;
    //anet_metal_buffer_t buf_ctx_dst = (anet_metal_buffer_t)buf_dst->context;

    return anet_metal_cpy_tensor_async(ctx_src, ctx_dst, src, dst);
}

static enum anet_status anet_backend_metal_graph_compute(anet_backend_t backend, anet_cgraph * cgraph) {
    anet_metal_t ctx = (anet_metal_t)backend->context;

    return anet_metal_graph_compute(ctx, cgraph);
}

static void anet_backend_metal_event_record(anet_backend_t backend, anet_backend_event_t event) {
    anet_metal_t ctx = (anet_metal_t)backend->context;
    anet_metal_event_t ev = (anet_metal_event_t)event->context;

    anet_metal_event_record(ctx, ev);
}

static void anet_backend_metal_event_wait(anet_backend_t backend, anet_backend_event_t event) {
    anet_metal_t ctx = (anet_metal_t)backend->context;
    anet_metal_event_t ev = (anet_metal_event_t)event->context;

    anet_metal_event_wait(ctx, ev);
}

static void anet_backend_metal_graph_optimize(anet_backend_t backend, anet_cgraph * cgraph, anet_backend_graph_optimize_params * params) {
    ANET_ASSERT(params && params->add_alloc_dep);

    // keep the MoE weighted-reduction inputs alive until the fused output so the
    // allocator cannot reuse them while the fused kernel is still reading them
    anet_metal_fusion_add_alloc_deps(params->user_data, params->add_alloc_dep, cgraph);

    anet_metal_t ctx = (anet_metal_t)backend->context;

    anet_metal_graph_optimize(ctx, cgraph);
}

static void anet_backend_metal_set_n_cb(anet_backend_t backend, int n_cb) {
    ANET_ASSERT(anet_backend_is_metal(backend));

    anet_metal_t ctx = (anet_metal_t)backend->context;

    anet_metal_set_n_cb(ctx, n_cb);
}

static anet_backend_i anet_backend_metal_i = {
    /* .get_name                = */ anet_backend_metal_name,
    /* .free                    = */ anet_backend_metal_free,
    /* .set_tensor_async        = */ anet_backend_metal_set_tensor_async,
    /* .get_tensor_async        = */ anet_backend_metal_get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ anet_backend_metal_cpy_tensor_async, // only needed for multi-GPU setups
    /* .synchronize             = */ anet_backend_metal_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ anet_backend_metal_graph_compute,
    /* .event_record            = */ anet_backend_metal_event_record,
    /* .event_wait              = */ anet_backend_metal_event_wait,
    /* .graph_optimize          = */ anet_backend_metal_graph_optimize,
};

static anet_guid_t anet_backend_metal_guid(void) {
    static anet_guid guid = { 0x81, 0xa1, 0x8b, 0x1e, 0x71, 0xec, 0x79, 0xed, 0x2b, 0x85, 0xdc, 0x8a, 0x61, 0x98, 0x30, 0xe6 };
    return &guid;
}

anet_backend_t anet_backend_metal_init(void) {
    anet_backend_dev_t dev = anet_backend_reg_dev_get(anet_backend_metal_reg(), 0);
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    anet_metal_t ctx = anet_metal_init(ctx_dev);
    if (ctx == NULL) {
        ANET_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return NULL;
    }

    anet_backend_t backend = (anet_backend_t) malloc(sizeof(anet_backend));

    *backend = {
        /* .guid      = */ anet_backend_metal_guid(),
        /* .interface = */ anet_backend_metal_i,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };

    anet_backend_metal_set_n_cb(backend, 1);

    return backend;
}

bool anet_backend_is_metal(anet_backend_t backend) {
    return backend != NULL && anet_guid_matches(backend->guid, anet_backend_metal_guid());
}

void anet_backend_metal_set_abort_callback(anet_backend_t backend, anet_abort_callback abort_callback, void * user_data) {
    ANET_ASSERT(anet_backend_is_metal(backend));

    anet_metal_t ctx = (anet_metal_t)backend->context;

    anet_metal_set_abort_callback(ctx, abort_callback, user_data);
}

bool anet_backend_metal_supports_family(anet_backend_t backend, int family) {
    ANET_ASSERT(anet_backend_is_metal(backend));

    anet_metal_t ctx = (anet_metal_t)backend->context;

    return anet_metal_supports_family(ctx, family);
}

void anet_backend_metal_capture_next_compute(anet_backend_t backend) {
    ANET_ASSERT(anet_backend_is_metal(backend));

    anet_metal_t ctx = (anet_metal_t)backend->context;

    anet_metal_capture_next_compute(ctx);
}

// backend device

static const char * anet_backend_metal_device_get_name(anet_backend_dev_t dev) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    const anet_metal_device_props * props_dev = anet_metal_device_get_props(ctx_dev);

    return props_dev->name;
}

static const char * anet_backend_metal_device_get_description(anet_backend_dev_t dev) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    return anet_metal_device_get_props(ctx_dev)->desc;
}

static void anet_backend_metal_device_get_memory(anet_backend_dev_t dev, size_t * free, size_t * total) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    anet_metal_device_get_memory(ctx_dev, free, total);
}

static enum anet_backend_dev_type anet_backend_metal_device_get_type(anet_backend_dev_t dev) {
    return ANET_BACKEND_DEVICE_TYPE_GPU;

    ANET_UNUSED(dev);
}

static void anet_backend_metal_device_get_props(anet_backend_dev_t dev, anet_backend_dev_props * props) {
    props->name        = anet_backend_metal_device_get_name(dev);
    props->description = anet_backend_metal_device_get_description(dev);
    props->type        = anet_backend_metal_device_get_type(dev);

    anet_backend_metal_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ true,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static anet_backend_t anet_backend_metal_device_init_backend(anet_backend_dev_t dev, const char * params) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    anet_metal_t ctx = anet_metal_init(ctx_dev);
    if (ctx == NULL) {
        ANET_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return NULL;
    }

    anet_backend_t backend = (anet_backend_t) malloc(sizeof(anet_backend));

    *backend = {
        /* .guid      = */ anet_backend_metal_guid(),
        /* .interface = */ anet_backend_metal_i,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };

    anet_backend_metal_set_n_cb(backend, 1);

    return backend;

    ANET_UNUSED(params);
}

static anet_backend_buffer_type_t anet_backend_metal_device_get_buffer_type(anet_backend_dev_t dev) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    const anet_metal_device_props * props_dev = anet_metal_device_get_props(ctx_dev);

    return props_dev->use_shared_buffers ? anet_backend_metal_buffer_type_shared(props_dev->device) : anet_backend_metal_buffer_type_private(props_dev->device);
}

static anet_backend_buffer_t anet_backend_metal_device_buffer_mapped(anet_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    anet_metal_buffer_t res = anet_metal_buffer_map(ctx_dev, ptr, size, max_tensor_size);

    const anet_metal_device_props * props_dev = anet_metal_device_get_props(ctx_dev);

    return anet_backend_buffer_init(anet_backend_metal_buffer_type_mapped(props_dev->device), anet_backend_metal_buffer_shared_i, res, size);
}

static bool anet_backend_metal_device_supports_op(anet_backend_dev_t dev, const anet_tensor * op) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    return anet_metal_device_supports_op(ctx_dev, op);
}

static bool anet_backend_metal_device_supports_buft(anet_backend_dev_t dev, anet_backend_buffer_type_t buft) {
    return
        buft->device == dev && (
        buft->iface.get_name == anet_backend_metal_buffer_type_shared_get_name ||
        buft->iface.get_name == anet_backend_metal_buffer_type_private_get_name ||
        buft->iface.get_name == anet_backend_metal_buffer_type_mapped_get_name);

    ANET_UNUSED(dev);
}

static int64_t get_op_batch_size(const anet_tensor * op) {
    switch (op->op) {
        case ANET_OP_MUL_MAT:
            return op->ne[1];
        case ANET_OP_MUL_MAT_ID:
            return op->ne[2];
        default:
            return anet_nrows(op);
    }
}

static bool anet_backend_metal_device_offload_op(anet_backend_dev_t dev, const anet_tensor * op) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    return (op->op == ANET_OP_MUL_MAT ||
            op->op == ANET_OP_MUL_MAT_ID) &&
            get_op_batch_size(op) >= anet_metal_device_get_props(ctx_dev)->op_offload_min_batch_size;
}

static anet_backend_event_t anet_backend_metal_device_event_new(anet_backend_dev_t dev) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    anet_metal_event_t event = anet_metal_device_event_init(ctx_dev);
    ANET_ASSERT(event);

    anet_backend_event_t ev = new anet_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };

    return ev;
}

static void anet_backend_metal_device_event_free(anet_backend_dev_t dev, anet_backend_event_t event) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    anet_metal_event_t ev = (anet_metal_event_t)event->context;

    anet_metal_device_event_free(ctx_dev, ev);

    delete event;
}

static void anet_backend_metal_device_event_synchronize(anet_backend_dev_t dev, anet_backend_event_t event) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    anet_metal_event_t evt = (anet_metal_event_t)event->context;

    anet_metal_device_event_synchronize(ctx_dev, evt);
}

static anet_backend_device_i anet_backend_metal_device_i = {
    /* .get_name             = */ anet_backend_metal_device_get_name,
    /* .get_description      = */ anet_backend_metal_device_get_description,
    /* .get_memory           = */ anet_backend_metal_device_get_memory,
    /* .get_type             = */ anet_backend_metal_device_get_type,
    /* .get_props            = */ anet_backend_metal_device_get_props,
    /* .init_backend         = */ anet_backend_metal_device_init_backend,
    /* .get_buffer_type      = */ anet_backend_metal_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ anet_backend_metal_device_buffer_mapped,
    /* .supports_op          = */ anet_backend_metal_device_supports_op,
    /* .supports_buft        = */ anet_backend_metal_device_supports_buft,
    /* .offload_op           = */ anet_backend_metal_device_offload_op,
    /* .event_new            = */ anet_backend_metal_device_event_new,
    /* .event_free           = */ anet_backend_metal_device_event_free,
    /* .event_synchronize    = */ anet_backend_metal_device_event_synchronize,
};

// backend registry

struct anet_backend_metal_reg {
    std::vector<anet_backend_dev_t> devices;
};

typedef struct anet_backend_metal_reg * anet_backend_metal_reg_t;

static anet_backend_metal_reg_t anet_backend_metal_reg_init(void) {
    anet_backend_metal_reg_t ctx = new struct anet_backend_metal_reg;

    return ctx;
}

static void anet_backend_metal_reg_free(anet_backend_metal_reg_t ctx) {
    delete ctx;
}

struct anet_backend_metal_reg_deleter {
    void operator()(anet_backend_metal_reg_t ctx) {
        anet_backend_metal_reg_free(ctx);
    }
};

typedef std::unique_ptr<struct anet_backend_metal_reg, anet_backend_metal_reg_deleter> anet_backend_metal_reg_ptr;

static const char * anet_backend_metal_reg_get_name(anet_backend_reg_t reg) {
    return ANET_METAL_NAME;

    ANET_UNUSED(reg);
}

static size_t anet_backend_metal_reg_device_count(anet_backend_reg_t reg) {
    anet_backend_metal_reg_t ctx = (anet_backend_metal_reg_t)reg->context;
    return ctx->devices.size();
}

static anet_backend_dev_t anet_backend_metal_reg_device_get(anet_backend_reg_t reg, size_t index) {
    anet_backend_metal_reg_t ctx = (anet_backend_metal_reg_t)reg->context;
    ANET_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static anet_backend_feature g_anet_backend_metal_features[] = {
#if defined(ANET_METAL_EMBED_LIBRARY)
    { "EMBED_LIBRARY", "1" },
#endif
    { NULL, NULL },
};

static anet_backend_feature * anet_backend_metal_get_features(anet_backend_reg_t reg) {
    return g_anet_backend_metal_features;

    ANET_UNUSED(reg);
}

// test/tune-only override for the FA vec (Q, NE) selection, reached via proc_address.
static void anet_backend_metal_tuning_set_fa_vec_override(int Q, int NE) {
    anet_metal_tuning::fa_vec_set_override({ (int8_t) Q, (int8_t) NE });
}

static void anet_backend_metal_tuning_clear_fa_vec_override(void) {
    anet_metal_tuning::fa_vec_clear_override();
}

static int anet_backend_metal_tuning_fa_vec_ne11_bucket(int64_t ne11) {
    return anet_metal_tuning::fa_vec_ne11_bucket(ne11);
}

static int anet_backend_metal_tuning_fa_vec_ne01_bucket(int64_t ne01) {
    return anet_metal_tuning::fa_vec_ne01_bucket(ne01);
}

static int anet_backend_metal_tuning_fa_vec_baseline_ne(int dk, int dv) {
    return anet_metal_tuning::fa_vec_baseline_ne(dk, dv);
}

static const char * anet_backend_metal_tuning_device_token(anet_backend_dev_t dev) {
    anet_metal_device_t ctx_dev = (anet_metal_device_t)dev->context;

    return anet_metal_device_id_token(anet_metal_device_get_props(ctx_dev)->device_id);
}

// generic fusion debugging API (ad-hoc proc-address mechanism): the test resolves the device
// fusion context once and passes that opaque handle to the rest of the functions
typedef void * anet_backend_fusion_t;

static anet_backend_fusion_t anet_backend_metal_fusion_get(anet_backend_dev_t dev) {
    return anet_metal_device_get_fusion_info((anet_metal_device_t)dev->context);
}

static void anet_backend_metal_fusion_stats_init(anet_backend_fusion_t finfo) {
    anet_metal_fusion_info_stats_init((struct anet_metal_fusion_info *) finfo);
}

static void anet_backend_metal_fusion_stats_reset(anet_backend_fusion_t finfo) {
    anet_metal_fusion_info_stats_reset((struct anet_metal_fusion_info *) finfo);
}

static int anet_backend_metal_fusion_stats_get(anet_backend_fusion_t finfo, const char ** labels, uint64_t * counts, int n) {
    return anet_metal_fusion_info_stats_get((struct anet_metal_fusion_info *) finfo, labels, counts, n);
}

static void anet_backend_metal_fusion_set_enabled(anet_backend_fusion_t finfo, bool enabled) {
    anet_metal_fusion_info_set_enabled((struct anet_metal_fusion_info *) finfo, enabled);
}

static void * anet_backend_metal_get_proc_address(anet_backend_reg_t reg, const char * name) {
    if (strcmp(name, "anet_backend_get_features") == 0) {
        return (void *)anet_backend_metal_get_features;
    }
    if (strcmp(name, "anet_backend_metal_tuning_set_fa_vec_override") == 0) {
        return (void *)anet_backend_metal_tuning_set_fa_vec_override;
    }
    if (strcmp(name, "anet_backend_metal_tuning_clear_fa_vec_override") == 0) {
        return (void *)anet_backend_metal_tuning_clear_fa_vec_override;
    }
    if (strcmp(name, "anet_backend_metal_tuning_fa_vec_ne11_bucket") == 0) {
        return (void *)anet_backend_metal_tuning_fa_vec_ne11_bucket;
    }
    if (strcmp(name, "anet_backend_metal_tuning_fa_vec_ne01_bucket") == 0) {
        return (void *)anet_backend_metal_tuning_fa_vec_ne01_bucket;
    }
    if (strcmp(name, "anet_backend_metal_tuning_fa_vec_baseline_ne") == 0) {
        return (void *)anet_backend_metal_tuning_fa_vec_baseline_ne;
    }
    if (strcmp(name, "anet_backend_metal_tuning_device_token") == 0) {
        return (void *)anet_backend_metal_tuning_device_token;
    }
    // generic fusion debugging API (ad-hoc proc-address mechanism, not part of the official
    // anet backend interface yet; a backend that adopts it exports these exact names)
    if (strcmp(name, "anet_backend_fusion_get") == 0) {
        return (void *)anet_backend_metal_fusion_get;
    }
    if (strcmp(name, "anet_backend_fusion_stats_init") == 0) {
        return (void *)anet_backend_metal_fusion_stats_init;
    }
    if (strcmp(name, "anet_backend_fusion_stats_reset") == 0) {
        return (void *)anet_backend_metal_fusion_stats_reset;
    }
    if (strcmp(name, "anet_backend_fusion_stats_get") == 0) {
        return (void *)anet_backend_metal_fusion_stats_get;
    }
    if (strcmp(name, "anet_backend_fusion_set_enabled") == 0) {
        return (void *)anet_backend_metal_fusion_set_enabled;
    }

    return NULL;

    ANET_UNUSED(reg);
}

static anet_backend_reg_i anet_backend_metal_reg_i = {
    /* .get_name         = */ anet_backend_metal_reg_get_name,
    /* .get_device_count = */ anet_backend_metal_reg_device_count,
    /* .get_device       = */ anet_backend_metal_reg_device_get,
    /* .get_proc_address = */ anet_backend_metal_get_proc_address,
};

static anet_backend_dev_t anet_backend_metal_device_init(anet_backend_reg_t reg, int device) {
    return new anet_backend_device {
        /* .iface   = */ anet_backend_metal_device_i,
        /* .reg     = */ reg,
        /* .context = */ anet_metal_device_get(device, g_devices),
    };
}

static void anet_backend_metal_device_free(anet_backend_dev_t dev) {
    delete dev;
}

struct anet_backend_device_deleter {
    void operator()(anet_backend_dev_t ctx) {
        anet_backend_metal_device_free(ctx);
    }
};

typedef std::unique_ptr<anet_backend_device, anet_backend_device_deleter> anet_backend_device_ptr;

anet_backend_reg_t anet_backend_metal_reg(void) {
    static anet_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);

        const char * env = getenv("ANET_METAL_DEVICES");
        if (env) {
            g_devices = atoi(env);
        }

        static std::vector<anet_backend_device_ptr> devs;

        if (!initialized) {
            // workaround macOS limitation (kIOGPUCommandBufferCallbackErrorImpactingInteractivity) until proper fix becomes possible
            setenv("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1", true);

            static anet_backend_metal_reg_ptr reg_ctx(anet_backend_metal_reg_init());

            for (int i = 0; i < g_devices; ++i) {
                auto * dev = anet_backend_metal_device_init(&reg, i);
                devs.emplace_back(dev);

                reg_ctx->devices.push_back(dev);
            }

            reg = {
                /* .api_version = */ ANET_BACKEND_API_VERSION,
                /* .iface       = */ anet_backend_metal_reg_i,
                /* .context     = */ reg_ctx.get(),
            };
        }

        initialized = true;
    }

    return &reg;
}

ANET_BACKEND_DL_IMPL(anet_backend_metal_reg)
