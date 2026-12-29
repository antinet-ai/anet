#include "anet-backend.h"
#include "anet-backend-impl.h"
#include "anet-cpu.h"
#include "repack.h"
#include "traits.h"
#include "anet-impl.h"
#include "amx/amx.h"

#include <cctype>
#include <string>
#include <vector>

#ifdef ANET_USE_CPU_HBM
#    include "hbm.h"
#endif

#ifdef ANET_USE_CPU_KLEIDIAI
#    include "kleidiai/kleidiai.h"
#endif

#ifdef ANET_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

#if defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <unistd.h>
#endif

#if defined(__APPLE__)
#    include <sys/sysctl.h>
#    include <sys/types.h>
#endif

// anet-backend interface

std::vector<anet_backend_buffer_type_t> & anet_backend_cpu_get_extra_buffer_types() {
    static std::vector<anet_backend_buffer_type_t> bufts = []() {
        std::vector<anet_backend_buffer_type_t> bufts;

#if defined(__AMX_INT8__) && defined(__AVX512VNNI__)
        if (anet_backend_amx_buffer_type()) {
            bufts.push_back(anet_backend_amx_buffer_type());
        }
#endif

#ifdef ANET_USE_CPU_RISCV64_SPACEMIT
        if (anet_backend_cpu_riscv64_spacemit_buffer_type()) {
            bufts.push_back(anet_backend_cpu_riscv64_spacemit_buffer_type());
        }
#endif

#ifdef ANET_USE_CPU_KLEIDIAI
        if (anet_backend_cpu_kleidiai_buffer_type()) {
            bufts.push_back(anet_backend_cpu_kleidiai_buffer_type());
        }
#endif

#ifdef ANET_USE_CPU_REPACK
        if (anet_backend_cpu_repack_buffer_type()) {
            bufts.push_back(anet_backend_cpu_repack_buffer_type());
        }
#endif

        return bufts;
    }();

    return bufts;
}

static anet_backend_buffer_type_t * anet_backend_cpu_device_get_extra_buffers_type(anet_backend_dev_t device) {
    static std::vector<anet_backend_buffer_type_t> extra_bufts = [] {
        std::vector<anet_backend_buffer_type_t> bufts = anet_backend_cpu_get_extra_buffer_types();
        bufts.push_back(nullptr);
        return bufts;
    }();

    return extra_bufts.data();

    ANET_UNUSED(device);
}

static bool anet_backend_cpu_is_extra_buffer_type(anet_backend_buffer_type_t buft) {
    for (auto * extra : anet_backend_cpu_get_extra_buffer_types()) {
        if (extra == buft) {
            return true;
        }
    }
    return false;
}

// CPU backend - backend (stream)

struct anet_backend_cpu_context {
    int                 n_threads;
    anet_threadpool_t   threadpool;

    uint8_t *           work_data;
    size_t              work_size;

    anet_abort_callback abort_callback;
    void *              abort_callback_data;

    bool                use_ref;  // use reference implementation
};

static const char * anet_backend_cpu_get_name(anet_backend_t backend) {
    return "CPU";

    ANET_UNUSED(backend);
}

static void anet_backend_cpu_free(anet_backend_t backend) {
    struct anet_backend_cpu_context * cpu_ctx = (struct anet_backend_cpu_context *)backend->context;
    delete[] cpu_ctx->work_data;
    delete cpu_ctx;
    delete backend;
}

struct anet_backend_plan_cpu {
    struct anet_cplan cplan;
    struct anet_cgraph cgraph;
};

static anet_backend_graph_plan_t anet_backend_cpu_graph_plan_create(anet_backend_t backend, const struct anet_cgraph * cgraph) {
    struct anet_backend_cpu_context * cpu_ctx = (struct anet_backend_cpu_context *)backend->context;

    struct anet_backend_plan_cpu * cpu_plan = new anet_backend_plan_cpu;

    cpu_plan->cplan = anet_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);
    cpu_plan->cgraph = *cgraph; // FIXME: deep copy

    if (cpu_plan->cplan.work_size > 0) {
        cpu_plan->cplan.work_data = new uint8_t[cpu_plan->cplan.work_size];
        if (cpu_plan->cplan.work_data == NULL) {
            delete cpu_plan;
            return NULL;
        }
    }

    cpu_plan->cplan.abort_callback      = cpu_ctx->abort_callback;
    cpu_plan->cplan.abort_callback_data = cpu_ctx->abort_callback_data;
    cpu_plan->cplan.use_ref             = cpu_ctx->use_ref;

    return cpu_plan;
}

static void anet_backend_cpu_graph_plan_free(anet_backend_t backend, anet_backend_graph_plan_t plan) {
    struct anet_backend_plan_cpu * cpu_plan = (struct anet_backend_plan_cpu *)plan;

    delete[] cpu_plan->cplan.work_data;
    delete cpu_plan;

    ANET_UNUSED(backend);
}

static enum anet_status anet_backend_cpu_graph_plan_compute(anet_backend_t backend, anet_backend_graph_plan_t plan) {
    struct anet_backend_plan_cpu * cpu_plan = (struct anet_backend_plan_cpu *)plan;

    return anet_graph_compute(&cpu_plan->cgraph, &cpu_plan->cplan);

    ANET_UNUSED(backend);
}

static enum anet_status anet_backend_cpu_graph_compute(anet_backend_t backend, struct anet_cgraph * cgraph) {
    struct anet_backend_cpu_context * cpu_ctx = (struct anet_backend_cpu_context *)backend->context;

    struct anet_cplan cplan = anet_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);

    if (cpu_ctx->work_size < cplan.work_size) {
        delete[] cpu_ctx->work_data;
        cpu_ctx->work_data = new uint8_t[cplan.work_size];
        if (cpu_ctx->work_data == NULL) {
            cpu_ctx->work_size = 0;
            return ANET_STATUS_ALLOC_FAILED;
        }
        cpu_ctx->work_size = cplan.work_size;
    }
    cplan.work_data = (uint8_t *)cpu_ctx->work_data;

    cplan.abort_callback      = cpu_ctx->abort_callback;
    cplan.abort_callback_data = cpu_ctx->abort_callback_data;
    cplan.use_ref             = cpu_ctx->use_ref;

    return anet_graph_compute(cgraph, &cplan);
}

static size_t anet_backend_cpu_graph_work_size(anet_backend_t backend, const struct anet_cgraph * cgraph) {
    const struct anet_backend_cpu_context * cpu_ctx = (const struct anet_backend_cpu_context *)backend->context;

    return anet_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool).work_size;
}

static const struct anet_backend_i anet_backend_cpu_i = {
    /* .get_name                = */ anet_backend_cpu_get_name,
    /* .free                    = */ anet_backend_cpu_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ anet_backend_cpu_graph_plan_create,
    /* .graph_plan_free         = */ anet_backend_cpu_graph_plan_free,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ anet_backend_cpu_graph_plan_compute,
    /* .graph_compute           = */ anet_backend_cpu_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static anet_guid_t anet_backend_cpu_guid(void) {
    static anet_guid guid = { 0xaa, 0x67, 0xc7, 0x43, 0x96, 0xe6, 0xa3, 0x8a, 0xe3, 0xaf, 0xea, 0x92, 0x36, 0xbc, 0xfc, 0x89 };
    return &guid;
}

anet_backend_t anet_backend_cpu_init(void) {
    // initialize CPU backend now to avoid slowing the first graph computation
    anet_cpu_init();

    struct anet_backend_cpu_context * ctx = new anet_backend_cpu_context;
    if (ctx == NULL) {
        return NULL;
    }

    ctx->n_threads           = ANET_DEFAULT_N_THREADS;
    ctx->threadpool          = NULL;
    ctx->work_data           = NULL;
    ctx->work_size           = 0;
    ctx->abort_callback      = NULL;
    ctx->abort_callback_data = NULL;
    ctx->use_ref             = false;

    anet_backend_t cpu_backend = new anet_backend {
        /* .guid    = */ anet_backend_cpu_guid(),
        /* .iface   = */ anet_backend_cpu_i,
        /* .device  = */ anet_backend_reg_dev_get(anet_backend_cpu_reg(), 0),
        /* .context = */ ctx,
    };

    if (cpu_backend == NULL) {
        delete ctx;
        return NULL;
    }

    return cpu_backend;
}

bool anet_backend_is_cpu(anet_backend_t backend) {
    return backend != NULL && anet_guid_matches(backend->guid, anet_backend_cpu_guid());
}

void anet_backend_cpu_set_n_threads(anet_backend_t backend_cpu, int n_threads) {
    ANET_ASSERT(anet_backend_is_cpu(backend_cpu));

    struct anet_backend_cpu_context * ctx = (struct anet_backend_cpu_context *)backend_cpu->context;
    ctx->n_threads = n_threads;
}

void anet_backend_cpu_set_threadpool(anet_backend_t backend_cpu, anet_threadpool_t threadpool) {
    ANET_ASSERT(anet_backend_is_cpu(backend_cpu));

    struct anet_backend_cpu_context * ctx = (struct anet_backend_cpu_context *)backend_cpu->context;

    if (ctx->threadpool && ctx->threadpool != threadpool) {
        // already had a different threadpool, pause/suspend it before switching
        anet_threadpool_pause(ctx->threadpool);
    }
    ctx->threadpool = threadpool;
}

void anet_backend_cpu_set_abort_callback(anet_backend_t backend_cpu, anet_abort_callback abort_callback, void * abort_callback_data) {
    ANET_ASSERT(anet_backend_is_cpu(backend_cpu));

    struct anet_backend_cpu_context * ctx = (struct anet_backend_cpu_context *)backend_cpu->context;
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = abort_callback_data;
}

void anet_backend_cpu_set_use_ref(anet_backend_t backend_cpu, bool use_ref) {
    ANET_ASSERT(anet_backend_is_cpu(backend_cpu));

    struct anet_backend_cpu_context * ctx = (struct anet_backend_cpu_context *)backend_cpu->context;
    ctx->use_ref = use_ref;
}

// CPU backend - device

struct anet_backend_cpu_device_context {
    std::string description = "CPU";

    anet_backend_cpu_device_context() {
#ifdef __APPLE__
        size_t len = 0;
        if (!sysctlbyname("machdep.cpu.brand_string", NULL, &len, NULL, 0)) {
            description.resize(len);
            sysctlbyname("machdep.cpu.brand_string", &description[0], &len, NULL, 0); // NOLINT
        }
#elif defined(__linux__)
        FILE * f = fopen("/proc/cpuinfo", "r");
        if (f) {
            char buf[1024];
            while (fgets(buf, sizeof(buf), f)) {
                if (strncmp(buf, "model name", 10) == 0) {
                    char * p = strchr(buf, ':');
                    if (p) {
                        p++;
                        while (std::isspace(*p)) {
                            p++;
                        }
                        while (std::isspace(p[strlen(p) - 1])) {
                            p[strlen(p) - 1] = '\0';
                        }
                        description = p;
                        break;
                    }
                }
            }
            fclose(f);
        }
#elif defined(_WIN32)
        HKEY hKey;
        if (RegOpenKeyEx(HKEY_LOCAL_MACHINE,
                        TEXT("HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0"),
                        0,
                        KEY_READ,
                        &hKey) == ERROR_SUCCESS) {
            DWORD cpu_brand_size = 0;
            if (RegQueryValueExA(hKey,
                                "ProcessorNameString",
                                NULL,
                                NULL,
                                NULL,
                                &cpu_brand_size) == ERROR_SUCCESS) {
                description.resize(cpu_brand_size);
                if (RegQueryValueExA(hKey,
                                    "ProcessorNameString",
                                    NULL,
                                    NULL,
                                    (LPBYTE)&description[0], // NOLINT
                                    &cpu_brand_size) == ERROR_SUCCESS) {
                    if (description.find('\0') != std::string::npos) {
                        description.resize(description.find('\0'));
                    }
                }
            }
            RegCloseKey(hKey);
        }
#endif
    }
};

static const char * anet_backend_cpu_device_get_name(anet_backend_dev_t dev) {
    return "CPU";

    ANET_UNUSED(dev);
}

static const char * anet_backend_cpu_device_get_description(anet_backend_dev_t dev) {
    struct anet_backend_cpu_device_context * ctx = (struct anet_backend_cpu_device_context *)dev->context;

    return ctx->description.c_str();
}

static void anet_backend_cpu_device_get_memory(anet_backend_dev_t dev, size_t * free, size_t * total) {
#ifdef _WIN32
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    *total = status.ullTotalPhys;
    *free = status.ullAvailPhys;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    *total = pages * page_size;

    // "free" system memory is ill-defined, for practical purposes assume that all of it is free:
    *free = *total;
#endif // _WIN32

    ANET_UNUSED(dev);
}

static enum anet_backend_dev_type anet_backend_cpu_device_get_type(anet_backend_dev_t dev) {
    return ANET_BACKEND_DEVICE_TYPE_CPU;

    ANET_UNUSED(dev);
}

static void anet_backend_cpu_device_get_props(anet_backend_dev_t dev, struct anet_backend_dev_props * props) {
    props->name        = anet_backend_cpu_device_get_name(dev);
    props->description = anet_backend_cpu_device_get_description(dev);
    props->type        = anet_backend_cpu_device_get_type(dev);
    anet_backend_cpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static anet_backend_t anet_backend_cpu_device_init_backend(anet_backend_dev_t dev, const char * params) {
    return anet_backend_cpu_init();

    ANET_UNUSED(dev);
    ANET_UNUSED(params);
}

static anet_backend_buffer_type_t anet_backend_cpu_device_get_buffer_type(anet_backend_dev_t dev) {
    return anet_backend_cpu_buffer_type();

    ANET_UNUSED(dev);
}

static anet_backend_buffer_t anet_backend_cpu_device_buffer_from_host_ptr(anet_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return anet_backend_cpu_buffer_from_ptr(ptr, size);

    ANET_UNUSED(dev);
    ANET_UNUSED(max_tensor_size);
}

static bool anet_backend_cpu_device_supports_op(anet_backend_dev_t dev, const struct anet_tensor * op) {
    const struct anet_tensor * src0 = op->src[0];
    const struct anet_tensor * src1 = op->src[1];

    if (op->op == ANET_OP_NONE || op->op == ANET_OP_RESHAPE || op->op == ANET_OP_VIEW || op->op == ANET_OP_PERMUTE || op->op == ANET_OP_TRANSPOSE) {
        return true;
    }

    // check extra buffer types
    // note: only the first sources are checked for extra buffer types to reduce overhead, increase if necessary
    for (int i = 0; i < 4; i++) {
        if (op->src[i] && op->src[i]->buffer &&
            anet_backend_cpu_is_extra_buffer_type(op->src[i]->buffer->buft)) {
            auto * buf_extra = (anet::cpu::extra_buffer_type *) op->src[i]->buffer->buft->context;
            return buf_extra->supports_op(dev, op);
        }
    }

    switch (op->op) {
        case ANET_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == ANET_TYPE_F32 && (!anet_flash_attn_ext_has_bias(op) || anet_flash_attn_ext_bias_is_indexed(op));
        case ANET_OP_CUSTOM: {
            const char * id = anet_internal_op_id(op);
            return id == NULL || anet_cpu_internal_op_supported(id);
        }
        case ANET_OP_CPY:
        case ANET_OP_SET_ROWS:
            return
                op->type != ANET_TYPE_IQ3_XXS &&
                op->type != ANET_TYPE_IQ3_S   &&
                op->type != ANET_TYPE_IQ2_XXS &&
                op->type != ANET_TYPE_IQ2_XS  &&
                op->type != ANET_TYPE_IQ2_S   &&
                op->type != ANET_TYPE_IQ1_S   &&
                op->type != ANET_TYPE_IQ1_M; // missing type_traits.from_float
        case ANET_OP_MUL_MAT:
            if (op->type != ANET_TYPE_F32 && op->type != ANET_TYPE_BF16) {
                return false;
            }
            if (anet_get_op_params_i32(op, 1) == ANET_HINT_SRC0_IS_HADAMARD &&
                src1->type != ANET_TYPE_F32 && src1->type != ANET_TYPE_F16) {
                // the hinted matmul is an FWHT of src1 for every src0 type, which reads F32 or F16 only;
                // with use_ref it takes the general path instead, so src1 has to pass the check below too
                return false;
            }
            // F16 in src1 is widened into the F32 work buffer, BF16 is widened or converted to vec_dot_type
            return src1->type == ANET_TYPE_F32 || src1->type == ANET_TYPE_BF16 ||
                   src1->type == anet_get_type_traits_cpu(src0->type)->vec_dot_type ||
                   (src1->type == ANET_TYPE_F16 && anet_get_type_traits_cpu(src0->type)->vec_dot_type == ANET_TYPE_F32);
        case ANET_OP_MUL_MAT_ID:
            if (op->type != ANET_TYPE_F32 && op->type != ANET_TYPE_BF16) {
                return false;
            }
            // src1 is converted to vec_dot_type from F32 or BF16 only
            return src1->type == ANET_TYPE_F32 || src1->type == ANET_TYPE_BF16 ||
                   src1->type == anet_get_type_traits_cpu(src0->type)->vec_dot_type;
        case ANET_OP_SOFT_MAX_BACK: {
            if (op->src[0]->type != ANET_TYPE_F32 || op->src[1]->type != ANET_TYPE_F32) {
                return false;
            }
            float max_bias = 0.0f;

            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));

            return max_bias == 0.0f;
        }
        case ANET_OP_IM2COL_BACK:
            return src0->type == ANET_TYPE_F32 && (src1->type == ANET_TYPE_F32 || src1->type == ANET_TYPE_F16);
        case ANET_OP_GET_ROWS_BACK:
            return src0->type == ANET_TYPE_F32 || src0->type == ANET_TYPE_F16;
        case ANET_OP_OUT_PROD:
            return (src0->type == ANET_TYPE_F32 ||
                    ((src0->type == ANET_TYPE_F16 || anet_is_quantized(src0->type)) && src0->ne[2] == src1->ne[2] && src0->ne[3] == src1->ne[3])) &&
                src1->type == ANET_TYPE_F32 && op->type == ANET_TYPE_F32;
        case ANET_OP_CONV_2D:
            return anet_is_contiguous(op->src[0]) &&
                   (src0->type == ANET_TYPE_F32 || src0->type == ANET_TYPE_F16) && src1->type == ANET_TYPE_F32;
        case ANET_OP_CONV_2D_DW:
            // the kernel is F32, F16 or BF16, the input is read as F32
            return (src0->type == ANET_TYPE_F32 || src0->type == ANET_TYPE_F16 || src0->type == ANET_TYPE_BF16) && src1->type == ANET_TYPE_F32;
        case ANET_OP_CONV_TRANSPOSE_1D:
        case ANET_OP_CONV_TRANSPOSE_2D:
        case ANET_OP_CONV_3D:
            // the kernel is F32 or F16, the input is read as F32
            return (src0->type == ANET_TYPE_F32 || src0->type == ANET_TYPE_F16) && src1->type == ANET_TYPE_F32;
        case ANET_OP_IM2COL:
            // the result type picks the kernel, and only the F16 one reads an F16 input
            return (op->type == ANET_TYPE_F32 && src1->type == ANET_TYPE_F32) ||
                   (op->type == ANET_TYPE_F16 && (src1->type == ANET_TYPE_F32 || src1->type == ANET_TYPE_F16)) ||
                   (op->type == ANET_TYPE_BF16 && src1->type == ANET_TYPE_F32);
        case ANET_OP_IM2COL_3D:
            return (op->type == ANET_TYPE_F32 || op->type == ANET_TYPE_F16) && src1->type == ANET_TYPE_F32;
        case ANET_OP_SSM_SCAN:
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != ANET_TYPE_F32) {
                    return false;
                }
            }
            return anet_get_op_params_i32(op, 0) == 1 || op->src[3]->ne[0] == 1;
        case ANET_OP_ADD:
        case ANET_OP_SUB:
        case ANET_OP_MUL:
        case ANET_OP_DIV:
            // a BF16 src1 only with a BF16 src0 and result (no F32 + BF16 kernel yet, e.g. for a residual add)
            return src1->type != ANET_TYPE_BF16 || (src0->type == ANET_TYPE_BF16 && op->type == ANET_TYPE_BF16);
        case ANET_OP_RMS_NORM:
            return (src0->type == ANET_TYPE_F32 || src0->type == ANET_TYPE_BF16) && op->type == src0->type;
        case ANET_OP_SSM_CONV:
            return (src0->type == ANET_TYPE_F32 || src0->type == ANET_TYPE_BF16) && op->type == src0->type &&
                   src1->type == ANET_TYPE_F32;
        case ANET_OP_SOFT_MAX:
        case ANET_OP_ARGSORT:
        case ANET_OP_TOP_K:
        case ANET_OP_SUM_ROWS:
        case ANET_OP_MEAN:
        case ANET_OP_ARGMAX:
        case ANET_OP_REPEAT_BACK:
        case ANET_OP_NORM:
        case ANET_OP_GROUP_NORM:
        case ANET_OP_L2_NORM:
        case ANET_OP_PAD:
        case ANET_OP_ROLL:
        case ANET_OP_TIMESTEP_EMBEDDING:
        case ANET_OP_ADD_REL_POS:
            // the kernels take an F32 src0 only
            return src0->type == ANET_TYPE_F32;
        case ANET_OP_ADD_ID:
            return src0->type == ANET_TYPE_F32 && src1->type == ANET_TYPE_F32;
        case ANET_OP_SET:
            return (src0->type == ANET_TYPE_F32 || src0->type == ANET_TYPE_I32) && src1->type == src0->type;
        case ANET_OP_COUNT_EQUAL:
            return src0->type == ANET_TYPE_I32 && src1->type == ANET_TYPE_I32;
        case ANET_OP_SILU_BACK:
        case ANET_OP_SIGMOID_BACK:
            return (src0->type == ANET_TYPE_F32 || src0->type == ANET_TYPE_F16) && src1->type == src0->type;
        case ANET_OP_POOL_1D:
        case ANET_OP_POOL_2D:
            return src0->type == ANET_TYPE_F32 || src0->type == ANET_TYPE_F16;
        case ANET_OP_POOL_2D_BACK:
            // the gradient is read as F32, the forward input only by MAX (as F32)
            return src0->type == ANET_TYPE_F32 && (src1->type == ANET_TYPE_F32 || anet_get_op_params_i32(op, 0) == ANET_OP_POOL_AVG);
        case ANET_OP_GET_REL_POS:
            // the result is F16, the values are copied without conversion
            return src0->type == ANET_TYPE_F16;
        case ANET_OP_RWKV_WKV6:
        case ANET_OP_GATED_LINEAR_ATTN:
        case ANET_OP_RWKV_WKV7:
        case ANET_OP_RMS_NORM_BACK:
        case ANET_OP_CROSS_ENTROPY_LOSS:
        case ANET_OP_CROSS_ENTROPY_LOSS_BACK:
        case ANET_OP_OPT_STEP_ADAMW:
        case ANET_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < ANET_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != ANET_TYPE_F32) {
                    return false;
                }
            }
            return true;
        default:
            return true;
    }
}

static bool anet_backend_cpu_device_supports_buft(anet_backend_dev_t dev, anet_backend_buffer_type_t buft) {
    return anet_backend_buft_is_host(buft) || anet_backend_cpu_is_extra_buffer_type(buft);
    ANET_UNUSED(dev);
}

static const struct anet_backend_device_i anet_backend_cpu_device_i = {
    /* .get_name             = */ anet_backend_cpu_device_get_name,
    /* .get_description      = */ anet_backend_cpu_device_get_description,
    /* .get_memory           = */ anet_backend_cpu_device_get_memory,
    /* .get_type             = */ anet_backend_cpu_device_get_type,
    /* .get_props            = */ anet_backend_cpu_device_get_props,
    /* .init_backend         = */ anet_backend_cpu_device_init_backend,
    /* .get_buffer_type      = */ anet_backend_cpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ anet_backend_cpu_device_buffer_from_host_ptr,
    /* .supports_op          = */ anet_backend_cpu_device_supports_op,
    /* .supports_buft        = */ anet_backend_cpu_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// CPU backend - backend (reg)

static const char * anet_backend_cpu_reg_get_name(anet_backend_reg_t reg) {
    return "CPU";

    ANET_UNUSED(reg);
}

static size_t anet_backend_cpu_reg_get_device_count(anet_backend_reg_t reg) {
    return 1;

    ANET_UNUSED(reg);
}

static anet_backend_dev_t anet_backend_cpu_reg_get_device(anet_backend_reg_t reg, size_t index) {
    ANET_ASSERT(index == 0);

    static anet_backend_cpu_device_context ctx;
    static anet_backend_device anet_backend_cpu_device = {
        /* .iface   = */ anet_backend_cpu_device_i,
        /* .reg     = */ reg,
        /* .context = */ &ctx,
    };

    return &anet_backend_cpu_device;
}

// This is intended to replace the the anet_cpu_has_* functions when loading the CPU backend dynamically,
// and additionally to allow other backends to expose their own list of features that applications can query using the same API
static anet_backend_feature * anet_backend_cpu_get_features(anet_backend_reg_t reg) {
    static std::vector<anet_backend_feature> features = []() {
        anet_cpu_init();

        std::vector<anet_backend_feature> features;
        if (anet_cpu_has_sse3()) {
            features.push_back({ "SSE3", "1" });
        }
        if (anet_cpu_has_ssse3()) {
            features.push_back({ "SSSE3", "1" });
        }
        if (anet_cpu_has_avx()) {
            features.push_back({ "AVX", "1" });
        }
        if (anet_cpu_has_avx_vnni()) {
            features.push_back({ "AVX_VNNI", "1" });
        }
        if (anet_cpu_has_avx2()) {
            features.push_back({ "AVX2", "1" });
        }
        if (anet_cpu_has_f16c()) {
            features.push_back({ "F16C", "1" });
        }
        if (anet_cpu_has_fma()) {
            features.push_back({ "FMA", "1" });
        }
        if (anet_cpu_has_bmi2()) {
            features.push_back({ "BMI2", "1" });
        }
        if (anet_cpu_has_avx512()) {
            features.push_back({ "AVX512", "1" });
        }
        if (anet_cpu_has_avx512_vbmi()) {
            features.push_back({ "AVX512_VBMI", "1" });
        }
        if (anet_cpu_has_avx512_vnni()) {
            features.push_back({ "AVX512_VNNI", "1" });
        }
        if (anet_cpu_has_avx512_bf16()) {
            features.push_back({ "AVX512_BF16", "1" });
        }
        if (anet_cpu_has_amx_int8()) {
            features.push_back({ "AMX_INT8", "1" });
        }
        if (anet_cpu_has_neon()) {
            features.push_back({ "NEON", "1" });
        }
        if (anet_cpu_has_arm_fma()) {
            features.push_back({ "ARM_FMA", "1" });
        }
        if (anet_cpu_has_fp16_va()) {
            features.push_back({ "FP16_VA", "1" });
        }
        if (anet_cpu_has_matmul_int8()) {
            features.push_back({ "MATMUL_INT8", "1" });
        }
        if (anet_cpu_has_sve()) {
            features.push_back({ "SVE", "1" });
        }
        if (anet_cpu_has_dotprod()) {
            features.push_back({ "DOTPROD", "1" });
        }
        if (anet_cpu_get_sve_cnt() > 0) {
            static std::string sve_cnt = std::to_string(anet_cpu_get_sve_cnt());
            features.push_back({ "SVE_CNT", sve_cnt.c_str() });
        }
        if (anet_cpu_has_sme()) {
            features.push_back({ "SME", "1" });
        }
        if (anet_cpu_has_sme2()) {
            features.push_back({ "SME2", "1" });
        }
        if (anet_cpu_has_riscv_v()) {
            features.push_back({ "RISCV_V", "1" });
        }
        if (anet_cpu_get_rvv_vlen() > 0) {
            static std::string rvv_vlen = std::to_string(anet_cpu_get_rvv_vlen());
            features.push_back({ "RVV_VLEN", rvv_vlen.c_str() });
        }
        if (anet_cpu_has_vsx()) {
            features.push_back({ "VSX", "1" });
        }
        if (anet_cpu_has_vxe()) {
            features.push_back({ "VXE", "1" });
        }
        if (anet_cpu_has_wasm_simd()) {
            features.push_back({ "WASM_SIMD", "1" });
        }
        if (anet_cpu_has_sgemm()) {
            features.push_back({ "SGEMM", "1" });
        }
    #ifdef ANET_USE_ACCELERATE
        features.push_back({ "ACCELERATE", "1" });
    #endif
    #ifdef ANET_USE_CPU_HBM
        features.push_back({ "CPU_HBM", "1" });
    #endif
    #ifdef ANET_USE_OPENMP
        features.push_back({ "OPENMP", "1" });
    #endif
    #ifdef ANET_USE_CPU_KLEIDIAI
        features.push_back({ "KLEIDIAI", "1" });
    #endif
    #ifdef ANET_USE_CPU_REPACK
        features.push_back({ "REPACK", "1" });
    #endif

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    ANET_UNUSED(reg);
}

static void * anet_backend_cpu_get_proc_address(anet_backend_reg_t reg, const char * name) {
    if (strcmp(name, "anet_backend_set_n_threads") == 0) {
        anet_backend_set_n_threads_t fct = anet_backend_cpu_set_n_threads;
        return (void *)fct;
    }
    if (strcmp(name, "anet_backend_graph_work_size") == 0) {
        anet_backend_graph_work_size_t fct = anet_backend_cpu_graph_work_size;
        return (void *)fct;
    }
    if (strcmp(name, "anet_backend_dev_get_extra_bufts") == 0) {
        anet_backend_dev_get_extra_bufts_t fct = anet_backend_cpu_device_get_extra_buffers_type;
        return (void *)fct;
    }
    if (strcmp(name, "anet_backend_get_features") == 0) {
        return (void *)anet_backend_cpu_get_features;
    }
    if (strcmp(name, "anet_backend_set_abort_callback") == 0) {
        return (void *)anet_backend_cpu_set_abort_callback;
    }
    if (strcmp(name, "anet_backend_cpu_numa_init") == 0) {
        return (void *)anet_numa_init;
    }
    if (strcmp(name, "anet_backend_cpu_is_numa") == 0) {
        return (void *)anet_is_numa;
    }
    if (strcmp(name, "anet_backend_cpu_set_use_ref") == 0) {
        return (void *)anet_backend_cpu_set_use_ref;
    }

    // threadpool - TODO:  move to anet-base
    if (strcmp(name, "anet_threadpool_new") == 0) {
        return (void *)anet_threadpool_new;
    }
    if (strcmp(name, "anet_threadpool_free") == 0) {
        return (void *)anet_threadpool_free;
    }
    if (strcmp(name, "anet_threadpool_pause") == 0) {
        return (void *)anet_threadpool_pause;
    }
    if (strcmp(name, "anet_backend_cpu_set_threadpool") == 0) {
        return (void *)anet_backend_cpu_set_threadpool;
    }

    return NULL;

    ANET_UNUSED(reg);
}

static const struct anet_backend_reg_i anet_backend_cpu_reg_i = {
    /* .get_name         = */ anet_backend_cpu_reg_get_name,
    /* .get_device_count = */ anet_backend_cpu_reg_get_device_count,
    /* .get_device       = */ anet_backend_cpu_reg_get_device,
    /* .get_proc_address = */ anet_backend_cpu_get_proc_address,
};

anet_backend_reg_t anet_backend_cpu_reg(void) {
    // init CPU feature detection
    anet_cpu_init();

    static struct anet_backend_reg anet_backend_cpu_reg = {
        /* .api_version = */ ANET_BACKEND_API_VERSION,
        /* .iface       = */ anet_backend_cpu_reg_i,
        /* .context     = */ NULL,
    };

    return &anet_backend_cpu_reg;
}

ANET_BACKEND_DL_IMPL(anet_backend_cpu_reg)
