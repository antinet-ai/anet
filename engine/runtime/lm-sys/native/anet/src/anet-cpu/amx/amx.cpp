#include "amx.h"
#include "common.h"
#include "mmq.h"
#include "anet-backend-impl.h"
#include "anet-backend.h"
#include "anet-impl.h"
#include "anet-cpu.h"
#include "traits.h"

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <cstdlib>
#include <cstring>
#include <memory>

#if defined(__AMX_INT8__) && defined(__AVX512VNNI__)

// AMX type_trais
namespace anet::cpu::amx {
class tensor_traits : public anet::cpu::tensor_traits {
    bool work_size(int /* n_threads */, const struct anet_tensor * op, size_t & size) override {
        size = anet_backend_amx_desired_wsize(op);
        return true;
    }

    bool compute_forward(struct anet_compute_params * params, struct anet_tensor * op) override {
        if (op->op == ANET_OP_MUL_MAT) {
            anet_backend_amx_mul_mat(params, op);
            return true;
        }
        return false;
    }
};

static anet::cpu::tensor_traits * get_tensor_traits(anet_backend_buffer_t, struct anet_tensor *) {
    static tensor_traits traits;
    return &traits;
}
}  // namespace anet::cpu::amx

// AMX buffer interface
static void anet_backend_amx_buffer_free_buffer(anet_backend_buffer_t buffer) {
    free(buffer->context);
}

static void * anet_backend_amx_buffer_get_base(anet_backend_buffer_t buffer) {
    return (void *) (buffer->context);
}

static enum anet_status anet_backend_amx_buffer_init_tensor(anet_backend_buffer_t buffer, struct anet_tensor * tensor) {
    tensor->extra = (void *) anet::cpu::amx::get_tensor_traits(buffer, tensor);

    ANET_UNUSED(buffer);
    return ANET_STATUS_SUCCESS;
}

static void anet_backend_amx_buffer_memset_tensor(anet_backend_buffer_t buffer, struct anet_tensor * tensor,
                                                  uint8_t value, size_t offset, size_t size) {
    memset((char *) tensor->data + offset, value, size);

    ANET_UNUSED(buffer);
}

static void anet_backend_amx_buffer_set_tensor(anet_backend_buffer_t buffer, struct anet_tensor * tensor,
                                               const void * data, size_t offset, size_t size) {
    if (qtype_has_amx_kernels(tensor->type)) {
        ANET_LOG_DEBUG("%s: amx repack tensor %s of type %s\n", __func__, tensor->name, anet_type_name(tensor->type));
        anet_backend_amx_convert_weight(tensor, data, offset, size);
    } else {
        memcpy((char *) tensor->data + offset, data, size);
    }

    ANET_UNUSED(buffer);
}

/*
// need to figure what we need to do with buffer->extra.
static void anet_backend_amx_buffer_get_tensor(anet_backend_buffer_t buffer, const struct anet_tensor * tensor, void * data, size_t offset, size_t size) {
    ANET_ASSERT(!qtype_has_amx_kernels(tensor->type));
    memcpy(data, (const char *)tensor->data + offset, size);

    ANET_UNUSED(buffer);
}

static bool anet_backend_amx_buffer_cpy_tensor(anet_backend_buffer_t buffer, const struct anet_tensor * src, struct anet_tensor * dst) {
    if (anet_backend_buffer_is_host(src->buffer)) {
        if (qtype_has_amx_kernels(src->type)) {
            anet_backend_amx_convert_weight(dst, src->data, 0, anet_nbytes(dst));
        } else {
            memcpy(dst->data, src->data, anet_nbytes(src));
        }
        return true;
    }
    return false;

    ANET_UNUSED(buffer);
}
*/

static void anet_backend_amx_buffer_clear(anet_backend_buffer_t buffer, uint8_t value) {
    memset(buffer->context, value, buffer->size);
}

static anet_backend_buffer_i anet_backend_amx_buffer_interface = {
    /* .free_buffer     = */ anet_backend_amx_buffer_free_buffer,
    /* .get_base        = */ anet_backend_amx_buffer_get_base,
    /* .init_tensor     = */ anet_backend_amx_buffer_init_tensor,
    /* .memset_tensor   = */ anet_backend_amx_buffer_memset_tensor,
    /* .set_tensor      = */ anet_backend_amx_buffer_set_tensor,
    /* .get_tensor      = */ nullptr,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ anet_backend_amx_buffer_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const char * anet_backend_amx_buffer_type_get_name(anet_backend_buffer_type_t buft) {
    return "AMX";

    ANET_UNUSED(buft);
}

static anet_backend_buffer_t anet_backend_amx_buffer_type_alloc_buffer(anet_backend_buffer_type_t buft, size_t size) {
    void * data = anet_aligned_malloc(size);
    if (data == NULL) {
        fprintf(stderr, "%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return anet_backend_buffer_init(buft, anet_backend_amx_buffer_interface, data, size);
}

static size_t anet_backend_amx_buffer_type_get_alignment(anet_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    ANET_UNUSED(buft);
}

namespace anet::cpu::amx {
class extra_buffer_type : anet::cpu::extra_buffer_type {
    bool supports_op(anet_backend_dev_t, const struct anet_tensor * op) override {
        if (op->op != ANET_OP_MUL_MAT) {
            return false;
        }
        auto * src0 = op->src[0];
        auto * src1 = op->src[1];

        if (!anet_is_contiguous(src0) || !anet_is_contiguous(src1)) {
            return false;
        }
        if (!src0->buffer || src0->buffer->buft != anet_backend_amx_buffer_type()) {
            return false;
        }
        if (src1->buffer && !anet_backend_buft_is_host(src1->buffer->buft)) {
            return false;
        }
        if (op->ne[0] % (TILE_N * 2)) {
            return false;
        }
        int alignment;
        switch (src0->type) {
            case ANET_TYPE_Q4_0:
            case ANET_TYPE_Q4_1:
            case ANET_TYPE_Q8_0:
                alignment = TILE_K;
                break;
            case ANET_TYPE_Q4_K:
            case ANET_TYPE_Q5_K:
            case ANET_TYPE_Q6_K:
            case ANET_TYPE_IQ4_XS:
                alignment = 256; // QK_K
                break;
            case ANET_TYPE_F16:
                alignment = 16;
                break;
            default:
                return false;
        }
        if (src0->ne[0] % alignment) {
            return false;
        }
        if (src1->type != ANET_TYPE_F32 || op->type != ANET_TYPE_F32) {
            return false;
        }
        return true;
    }

    anet::cpu::tensor_traits * get_tensor_traits(const struct anet_tensor * op) override {
        if (op->op == ANET_OP_MUL_MAT && op->src[0]->buffer &&
            op->src[0]->buffer->buft == anet_backend_amx_buffer_type()) {
            return (anet::cpu::tensor_traits *) op->src[0]->extra;
        }

        return nullptr;
    }
};
}  // namespace anet::cpu::amx

static size_t anet_backend_amx_buffer_type_get_alloc_size(anet_backend_buffer_type_t buft, const anet_tensor * tensor) {
    return anet_backend_amx_get_alloc_size(tensor);

    ANET_UNUSED(buft);
}

#define ARCH_GET_XCOMP_PERM     0x1022
#define ARCH_REQ_XCOMP_PERM     0x1023
#define XFEATURE_XTILECFG       17
#define XFEATURE_XTILEDATA      18

static bool anet_amx_init() {
#if defined(__linux__)
    if (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)) {
        fprintf(stderr, "AMX is not ready to be used!\n");
        return false;
    }
    return true;
#elif defined(_WIN32)
    return true;
#else
    return false;
#endif
}

anet_backend_buffer_type_t anet_backend_amx_buffer_type() {
    static struct anet_backend_buffer_type anet_backend_buffer_type_amx = {
        /* .iface = */ {
                        /* .get_name            = */ anet_backend_amx_buffer_type_get_name,
                        /* .alloc_buffer        = */ anet_backend_amx_buffer_type_alloc_buffer,
                        /* .alloc_buffer_n      = */ nullptr,
                        /* .get_alignment       = */ anet_backend_amx_buffer_type_get_alignment,
                        /* .get_max_size        = */ nullptr,  // defaults to SIZE_MAX
                        /* .get_alloc_size      = */ anet_backend_amx_buffer_type_get_alloc_size,
                        /* .get_alloc_size_n    = */ NULL,
                        /* .is_host             = */ nullptr,
                        },
        /* .device  = */ anet_backend_reg_dev_get(anet_backend_cpu_reg(), 0),
        /* .context = */ new anet::cpu::amx::extra_buffer_type(),
    };

    if (!anet_amx_init()) {
        return nullptr;
    }

    return &anet_backend_buffer_type_amx;
}

#endif  // defined(__AMX_INT8__) && defined(__AVX512VNNI__)
