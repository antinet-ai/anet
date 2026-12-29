#include "anet.h"
#include "anet-impl.h"
#include "anet-blas.h"
#include "anet-backend-impl.h"

#include <future>
#include <vector>
#include <cstring>

#if defined(ANET_BLAS_USE_ACCELERATE)
#   include <Accelerate/Accelerate.h>
#elif defined(ANET_BLAS_USE_MKL)
#   include <mkl.h>
#elif defined(ANET_BLAS_USE_BLIS)
#   include <blis.h>
#elif defined(ANET_BLAS_USE_NVPL)
#   include <nvpl_blas.h>
#else
#   include <cblas.h>
#endif

struct anet_backend_blas_context {
    int n_threads = ANET_DEFAULT_N_THREADS;
    std::unique_ptr<char[]> work_data;
    size_t work_size = 0;
#ifndef ANET_USE_OPENMP
    std::vector<std::future<void>> tasks;
#endif
};

#if defined(ANET_BLAS_USE_ACCELERATE)
// Accelerate chooses its own thread count unless each calling thread asks it
// not to, which would take more cores than the engine's thread setting allows
// (specs/0155, ACC-2). On Apple silicon one single-threaded call already
// keeps the cluster's matrix unit busy: measured on the M4, splitting a
// multiply across the engine's threads in bands was 10% slower end to end
// than one call on the thread the scheduler runs it on.
static bool anet_blas_hold_to_calling_thread(void) {
    if (__builtin_available(macOS 15.0, *)) {
        return BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) == 0;
    }
    return false;
}

static void anet_blas_sgemm_on_calling_thread(
        int64_t m, int64_t n, int64_t k,
        const float * y, int64_t ldy,
        const float * x, int64_t ldx,
        float * d, int64_t ldd) {
    // The device is registered only where this holds (ACC-1), so a refusal
    // here means the system changed under a running engine.
    if (!anet_blas_hold_to_calling_thread()) {
        ANET_ABORT("Accelerate refused single-threaded BLAS, so the engine's thread cap cannot hold");
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                m, n, k,
                1.0f, y, ldy,
                      x, ldx,
                0.0f, d, ldd);
}
#endif

// the room for the weight as F32
static size_t anet_backend_blas_mul_mat_work_size(const struct anet_tensor * dst) {
    const struct anet_tensor * src0 = dst->src[0];

    return src0->type == ANET_TYPE_F32 ? 0 : anet_nelements(src0)*sizeof(float);
}

static void anet_backend_blas_mul_mat(anet_backend_blas_context * ctx, struct anet_tensor * dst) {
    const struct anet_tensor * src0 = dst->src[0];
    const struct anet_tensor * src1 = dst->src[1];

    ANET_TENSOR_BINARY_OP_LOCALS

    const enum anet_type type = src0->type;

    ANET_ASSERT(ne0 == ne01);
    ANET_ASSERT(ne1 == ne11);
    ANET_ASSERT(ne2 == ne12);
    ANET_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    ANET_ASSERT(nb00 == anet_type_size(type));
    ANET_ASSERT(nb10 == anet_type_size(src1->type));

    // dst cannot be transposed or permuted
    ANET_ASSERT(nb0 == sizeof(float));
    ANET_ASSERT(nb0 <= nb1);
    ANET_ASSERT(nb1 <= nb2);
    ANET_ASSERT(nb2 <= nb3);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    const int64_t ne_plane      = ne01*ne00;
    const size_t  desired_wsize = anet_backend_blas_mul_mat_work_size(dst);

    if (ctx->work_size < desired_wsize) {
        ctx->work_data.reset(new char[desired_wsize]);
        ctx->work_size = desired_wsize;
    }
    void * wdata = ctx->work_data.get();

    // convert src0 to float
    if (type != ANET_TYPE_F32) {
        const auto * type_traits = anet_get_type_traits(type);
        anet_to_float_t const to_float = type_traits->to_float;

        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                const void  *       x      = (char *)  src0->data + i02*nb02          + i03*nb03;
                      float * const wplane = (float *) wdata      + i02*ne_plane      + i03*ne02*ne_plane;

                const int min_cols_per_thread = 4096;
                const int min_rows_per_thread = std::max((int)(min_cols_per_thread/ne00), 1);
                const int n_threads = std::max(std::min(ctx->n_threads, (int)(ne01/min_rows_per_thread)), 1);

#ifdef ANET_USE_OPENMP
                #pragma omp parallel for num_threads(n_threads)
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    to_float((const char *) x + i01*nb01, wplane + i01*ne00, ne00);
                }
#else
                for (int i = 1; i < n_threads; i++) {
                    const int64_t start =       i*ne01/n_threads;
                    const int64_t end   = (i + 1)*ne01/n_threads;
                    if (start < end) {
                        ctx->tasks.push_back(std::async(std::launch::async, [=]() {
                            for (int64_t i01 = start; i01 < end; i01++) {
                                to_float((const char *) x + i01*nb01, wplane + i01*ne00, ne00);
                            }
                        }));
                    }
                }
                {
                    // reuse the current thread for the first task
                    const int64_t start = 0;
                    const int64_t end   = ne01/n_threads;
                    for (int64_t i01 = start; i01 < end; i01++) {
                        to_float((const char *) x + i01*nb01, wplane + i01*ne00, ne00);
                    }
                }
#endif
            }
        }

#ifndef ANET_USE_OPENMP
        // wait for all tasks to finish
        for (auto & task : ctx->tasks) {
            task.get();
        }
        ctx->tasks.clear();
#endif
    }

#if defined(ANET_BLAS_USE_OPENBLAS)
    openblas_set_num_threads(ctx->n_threads);
#elif defined(ANET_BLAS_USE_BLIS)
    bli_thread_set_num_threads(ctx->n_threads);
#elif defined(ANET_BLAS_USE_NVPL)
    nvpl_blas_set_num_threads(ctx->n_threads);
#elif defined(ANET_BLAS_USE_MKL)
    mkl_set_num_threads(ctx->n_threads);
#endif

    for (int64_t i13 = 0; i13 < ne13; i13++) {
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            const int64_t i03 = i13/r3;
            const int64_t i02 = i12/r2;

            const float * x = (float *) ((char *) src0->data + i02*nb02 + i03*nb03);
            const float * y = (float *) ((char *) src1->data + i12*nb12 + i13*nb13);
                  float * d = (float *) ((char *)  dst->data + i12*nb2  + i13*nb3);

            if (type != ANET_TYPE_F32) {
                x = (float *) wdata + i02*ne_plane + i03*ne02*ne_plane;
            }

#if defined(ANET_BLAS_USE_ACCELERATE)
            anet_blas_sgemm_on_calling_thread(ne1, ne01, ne10, y, ne10, x, ne00, d, ne01);
#else
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        ne1, ne01, ne10,
                        1.0f,   y, ne10,
                                x, ne00,
                        0.0f,   d, ne01);
#endif
        }
    }
}

static void anet_backend_blas_out_prod(anet_backend_blas_context * ctx, struct anet_tensor * dst) {
    const struct anet_tensor * src0 = dst->src[0];
    const struct anet_tensor * src1 = dst->src[1];

    ANET_TENSOR_BINARY_OP_LOCALS

    ANET_ASSERT(ne0  == ne00);
    ANET_ASSERT(ne1  == ne10);
    ANET_ASSERT(ne2  == ne02);
    ANET_ASSERT(ne02 == ne12);
    ANET_ASSERT(ne3  == ne13);
    ANET_ASSERT(ne03 == ne13);

    // we don't support permuted src0 or src1
    ANET_ASSERT(nb00 == sizeof(float));

    // dst cannot be transposed or permuted
    ANET_ASSERT(nb0 == sizeof(float));
    // ANET_ASSERT(nb0 <= nb1);
    // ANET_ASSERT(nb1 <= nb2);
    // ANET_ASSERT(nb2 <= nb3);

    // Arguments to anet_compute_forward_out_prod (expressed as major,minor)
    // src0: (k,n)
    // src1: (k,m)
    // dst:  (m,n)
    //
    // Arguments to sgemm (see )
    // Also expressed as (major,minor)
    // a: (m,k): so src1 transposed
    // b: (k,n): so src0
    // c: (m,n)
    //
    // However, if anet_is_transposed(src1) is true, then
    // src1->data already contains a transposed version, so sgemm mustn't
    // transpose it further.

    int n = src0->ne[0];
    int k = src0->ne[1];
    int m = src1->ne[0];

    CBLAS_TRANSPOSE transposeA;
    int lda;

    if (!anet_is_transposed(src1)) {
        transposeA = CblasTrans;
        lda = m;
    } else {
        transposeA = CblasNoTrans;
        lda = k;
    }

    float * a = (float *) ((char *) src1->data);
    float * b = (float *) ((char *) src0->data);
    float * c = (float *) ((char *) dst->data);

#if defined(ANET_BLAS_USE_ACCELERATE)
    if (!anet_blas_hold_to_calling_thread()) {
        ANET_ABORT("Accelerate refused single-threaded BLAS, so the engine's thread cap cannot hold");
    }
#endif
    cblas_sgemm(CblasRowMajor, transposeA, CblasNoTrans, m, n, k, 1.0, a, lda, b, n, 0.0, c, n);

    ANET_UNUSED(ctx);
}

// backend interface

static const char * anet_backend_blas_get_name(anet_backend_t backend) {
    return "BLAS";

    ANET_UNUSED(backend);
}

static void anet_backend_blas_free(anet_backend_t backend) {
    anet_backend_blas_context * ctx = (anet_backend_blas_context *)backend->context;
    delete ctx;
    delete backend;
}

static enum anet_status anet_backend_blas_graph_compute(anet_backend_t backend, struct anet_cgraph * cgraph) {
    anet_backend_blas_context * ctx = (anet_backend_blas_context *)backend->context;

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct anet_tensor * node = cgraph->nodes[i];

        if ((node->flags & ANET_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        switch (node->op) {
            case ANET_OP_MUL_MAT:
                anet_backend_blas_mul_mat(ctx, node);
                break;

            case ANET_OP_OUT_PROD:
                anet_backend_blas_out_prod(ctx, node);
                break;

            case ANET_OP_NONE:
            case ANET_OP_RESHAPE:
            case ANET_OP_VIEW:
            case ANET_OP_PERMUTE:
            case ANET_OP_TRANSPOSE:
                break;

            default:
                ANET_ABORT("%s: unsupported op %s\n", __func__, anet_op_desc(node));
        }
    }

    return ANET_STATUS_SUCCESS;

    ANET_UNUSED(backend);
}

static size_t anet_backend_blas_graph_work_size(anet_backend_t backend, const struct anet_cgraph * cgraph) {
    size_t work_size = 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const struct anet_tensor * node = cgraph->nodes[i];
        if (node->op == ANET_OP_MUL_MAT && (node->flags & ANET_TENSOR_FLAG_COMPUTE) != 0) {
            work_size = std::max(work_size, anet_backend_blas_mul_mat_work_size(node));
        }
    }
    return work_size;

    ANET_UNUSED(backend);
}

static struct anet_backend_i blas_backend_i = {
    /* .get_name                = */ anet_backend_blas_get_name,
    /* .free                    = */ anet_backend_blas_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ anet_backend_blas_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static anet_guid_t anet_backend_blas_guid(void) {
    static anet_guid guid = { 0x12, 0xa8, 0xae, 0xf4, 0xc0, 0x1e, 0x61, 0x97, 0x8f, 0xeb, 0x33, 0x04, 0xa1, 0x33, 0x51, 0x2d };
    return &guid;
}

anet_backend_t anet_backend_blas_init(void) {
    anet_backend_blas_context * ctx = new anet_backend_blas_context;

    anet_backend_t backend = new anet_backend {
        /* .guid    = */ anet_backend_blas_guid(),
        /* .iface   = */ blas_backend_i,
        /* .device  = */ anet_backend_reg_dev_get(anet_backend_blas_reg(), 0),
        /* .context = */ ctx,
    };

#if defined(ANET_BLAS_USE_OPENBLAS) && defined(ANET_USE_OPENMP)
    if (openblas_get_parallel() != OPENBLAS_OPENMP) {
        ANET_LOG_DEBUG("%s: warning: anet is using OpenMP, but OpenBLAS was compiled without OpenMP support\n", __func__);
    }
#endif

#if defined(BLIS_ENABLE_CBLAS) && defined(ANET_USE_OPENMP) && !defined(BLIS_ENABLE_OPENMP)
    ANET_LOG_DEBUG("%s: warning: anet is using OpenMP, but BLIS was compiled without OpenMP support\n", __func__);
#endif

    return backend;
}

bool anet_backend_is_blas(anet_backend_t backend) {
    return backend != NULL && anet_guid_matches(backend->guid, anet_backend_blas_guid());
}

void anet_backend_blas_set_n_threads(anet_backend_t backend_blas, int n_threads) {
    ANET_ASSERT(anet_backend_is_blas(backend_blas));

    anet_backend_blas_context * ctx = (anet_backend_blas_context *)backend_blas->context;
    ctx->n_threads = n_threads;
}

// device interface

static const char * anet_backend_blas_device_get_name(anet_backend_dev_t dev) {
    return "BLAS";

    ANET_UNUSED(dev);
}

static const char * anet_backend_blas_device_get_description(anet_backend_dev_t dev) {
    #if defined(ANET_BLAS_USE_ACCELERATE)
        return "Accelerate";
    #elif defined(ANET_BLAS_USE_MKL)
        return "MKL";
    #elif defined(ANET_BLAS_USE_AOCL)
        return "AOCL-BLAS";
    #elif defined(ANET_BLAS_USE_BLIS)
        return "BLIS";
    #elif defined(ANET_BLAS_USE_NVPL)
        return "NVPL";
    #elif defined(ANET_BLAS_USE_OPENBLAS)
        return "OpenBLAS";
    #else
        return "BLAS";
    #endif

    ANET_UNUSED(dev);
}

static void anet_backend_blas_device_get_memory(anet_backend_dev_t dev, size_t * free, size_t * total) {
    // no memory to report
    *free  = 0;
    *total = 0;

    ANET_UNUSED(dev);
}

static enum anet_backend_dev_type anet_backend_blas_device_get_type(anet_backend_dev_t dev) {
    return ANET_BACKEND_DEVICE_TYPE_ACCEL;

    ANET_UNUSED(dev);
}

static void anet_backend_blas_device_get_props(anet_backend_dev_t dev, struct anet_backend_dev_props * props) {
    props->name        = anet_backend_blas_device_get_name(dev);
    props->description = anet_backend_blas_device_get_description(dev);
    props->type        = anet_backend_blas_device_get_type(dev);
    anet_backend_blas_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static anet_backend_t anet_backend_blas_device_init_backend(anet_backend_dev_t dev, const char * params) {
    return anet_backend_blas_init();

    ANET_UNUSED(dev);
    ANET_UNUSED(params);
}

static anet_backend_buffer_type_t anet_backend_blas_device_get_buffer_type(anet_backend_dev_t dev) {
    return anet_backend_cpu_buffer_type();

    ANET_UNUSED(dev);
}

static anet_backend_buffer_t anet_backend_blas_device_buffer_from_host_ptr(anet_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return anet_backend_cpu_buffer_from_ptr(ptr, size);

    ANET_UNUSED(dev);
    ANET_UNUSED(max_tensor_size);
}

static bool anet_backend_blas_device_supports_op(anet_backend_dev_t dev, const struct anet_tensor * op) {
    const struct anet_tensor * src0 = op->src[0];
    const struct anet_tensor * src1 = op->src[1];

    if (anet_get_src_scale(op, 0)) {
        return false;
    }

    switch (op->op) {
        case ANET_OP_NONE:
        case ANET_OP_RESHAPE:
        case ANET_OP_VIEW:
        case ANET_OP_PERMUTE:
        case ANET_OP_TRANSPOSE:
            return true;

        case ANET_OP_MUL_MAT:
        {
            // BLAS usually is only faster for large matrices
            const struct anet_tensor * src0 = op->src[0];
            const struct anet_tensor * src1 = op->src[1];

            const int64_t ne10 = src1->ne[0];

            const int64_t ne0 = op->ne[0];
            const int64_t ne1 = op->ne[1];

            // TODO: find the optimal value
            const int64_t min_batch = 32;

            // default back to CPU fast path
            if (anet_get_op_params_i32(op, 1) == ANET_HINT_SRC0_IS_HADAMARD) {
                return false;
            }

            // Quantized weights stay on the CPU kernels, which multiply them
            // without a converted copy; only F32, F16 and BF16 weights come
            // here, so the work buffer is bounded by the largest of those
            // (specs/0155, ACC-3, ACC-4). A weight with few output rows, such
            // as a mixture-of-experts router, gains less from the matrix unit
            // than the graph split around it costs, so it stays too.
            const int64_t min_weight_rows = 256;
            const bool converted_type = src0->type == ANET_TYPE_F32 ||
                                        src0->type == ANET_TYPE_F16 ||
                                        src0->type == ANET_TYPE_BF16;
            if (op->type != ANET_TYPE_F32) { // the result is written as F32
                return false;
            }

            return anet_is_contiguous(src0) &&
                   anet_is_contiguous(src1) &&
                   src1->type == ANET_TYPE_F32 &&
                   (ne0 >= min_batch && ne1 >= min_batch && ne10 >= min_batch) &&
                   src0->ne[1] >= min_weight_rows &&
                   converted_type;
        }

        case ANET_OP_OUT_PROD:
            return op->src[0]->type == ANET_TYPE_F32 &&
                   op->src[1]->type == ANET_TYPE_F32 &&
                   anet_is_matrix(src0) &&
                   anet_is_matrix(src1) &&
                   anet_is_contiguous(src0) &&
                   (anet_is_contiguous(src1) || anet_is_transposed(src1)) &&
                   (src0->type == ANET_TYPE_F32 || anet_get_type_traits(src0->type)->to_float != NULL);

        default:
            return false;

    }

    ANET_UNUSED(dev);
}

static bool anet_backend_blas_device_supports_buft(anet_backend_dev_t dev, anet_backend_buffer_type_t buft) {
    return anet_backend_buft_is_host(buft);

    ANET_UNUSED(dev);
}

static const struct anet_backend_device_i anet_backend_blas_device_i = {
    /* .get_name             = */ anet_backend_blas_device_get_name,
    /* .get_description      = */ anet_backend_blas_device_get_description,
    /* .get_memory           = */ anet_backend_blas_device_get_memory,
    /* .get_type             = */ anet_backend_blas_device_get_type,
    /* .get_props            = */ anet_backend_blas_device_get_props,
    /* .init_backend         = */ anet_backend_blas_device_init_backend,
    /* .get_buffer_type      = */ anet_backend_blas_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ anet_backend_blas_device_buffer_from_host_ptr,
    /* .supports_op          = */ anet_backend_blas_device_supports_op,
    /* .supports_buft        = */ anet_backend_blas_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// backend reg interface

static const char * anet_backend_blas_reg_get_name(anet_backend_reg_t reg) {
    return "BLAS";

    ANET_UNUSED(reg);
}

static size_t anet_backend_blas_reg_get_device_count(anet_backend_reg_t reg) {
#if defined(ANET_BLAS_USE_ACCELERATE)
    // Without a way to hold Accelerate to the engine's threads (macOS before
    // 15), the engine runs without this backend (specs/0155, ACC-1).
    return anet_blas_hold_to_calling_thread() ? 1 : 0;
#else
    return 1;
#endif

    ANET_UNUSED(reg);
}

static anet_backend_dev_t anet_backend_blas_reg_get_device(anet_backend_reg_t reg, size_t index) {
    ANET_ASSERT(index == 0);

    static anet_backend_device anet_backend_blas_device = {
        /* .iface   = */ anet_backend_blas_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &anet_backend_blas_device;

    ANET_UNUSED(reg);
    ANET_UNUSED(index);
}

static void * anet_backend_blas_get_proc_address(anet_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "anet_backend_set_n_threads") == 0) {
        return (void *)anet_backend_blas_set_n_threads;
    }
    if (std::strcmp(name, "anet_backend_graph_work_size") == 0) {
        anet_backend_graph_work_size_t fct = anet_backend_blas_graph_work_size;
        return (void *)fct;
    }
    return NULL;

    ANET_UNUSED(reg);
    ANET_UNUSED(name);
}

static const struct anet_backend_reg_i anet_backend_blas_reg_i = {
    /* .get_name         = */ anet_backend_blas_reg_get_name,
    /* .get_device_count = */ anet_backend_blas_reg_get_device_count,
    /* .get_device       = */ anet_backend_blas_reg_get_device,
    /* .get_proc_address = */ anet_backend_blas_get_proc_address,
};

anet_backend_reg_t anet_backend_blas_reg(void) {
    static struct anet_backend_reg anet_backend_blas_reg = {
        /* .api_version = */ ANET_BACKEND_API_VERSION,
        /* .iface       = */ anet_backend_blas_reg_i,
        /* .context     = */ NULL,
    };

    return &anet_backend_blas_reg;
}

ANET_BACKEND_DL_IMPL(anet_backend_blas_reg)
