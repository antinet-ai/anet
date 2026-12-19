#pragma once

#include "anet.h"
#include "anet-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

    // the compute plan that needs to be prepared for anet_graph_compute()
    // since
    struct anet_cplan {
        size_t    work_size; // size of work buffer, calculated by `anet_graph_plan()`
        uint8_t * work_data; // work buffer, to be allocated by caller before calling to `anet_graph_compute()`

        int n_threads;
        struct anet_threadpool * threadpool;

        // abort anet_graph_compute when true
        anet_abort_callback abort_callback;
        void *              abort_callback_data;

        // use only reference implementations
        bool use_ref;
    };

    // numa strategies
    enum anet_numa_strategy {
        ANET_NUMA_STRATEGY_DISABLED   = 0,
        ANET_NUMA_STRATEGY_DISTRIBUTE = 1,
        ANET_NUMA_STRATEGY_ISOLATE    = 2,
        ANET_NUMA_STRATEGY_NUMACTL    = 3,
        ANET_NUMA_STRATEGY_MIRROR     = 4,
        ANET_NUMA_STRATEGY_COUNT
    };

    ANET_BACKEND_API void    anet_numa_init(enum anet_numa_strategy numa); // call once for better performance on NUMA systems
    ANET_BACKEND_API bool    anet_is_numa(void); // true if init detected that system has >1 NUMA node

    ANET_BACKEND_API struct anet_tensor * anet_new_i32(struct anet_context * ctx, int32_t value);
    ANET_BACKEND_API struct anet_tensor * anet_new_f32(struct anet_context * ctx, float value);

    ANET_BACKEND_API struct anet_tensor * anet_set_i32 (struct anet_tensor * tensor, int32_t value);
    ANET_BACKEND_API struct anet_tensor * anet_set_f32 (struct anet_tensor * tensor, float value);

    ANET_BACKEND_API int32_t anet_get_i32_1d(const struct anet_tensor * tensor, int i);
    ANET_BACKEND_API void    anet_set_i32_1d(const struct anet_tensor * tensor, int i, int32_t value);

    ANET_BACKEND_API int32_t anet_get_i32_nd(const struct anet_tensor * tensor, int i0, int i1, int i2, int i3);
    ANET_BACKEND_API void    anet_set_i32_nd(const struct anet_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value);

    ANET_BACKEND_API float   anet_get_f32_1d(const struct anet_tensor * tensor, int i);
    ANET_BACKEND_API void    anet_set_f32_1d(const struct anet_tensor * tensor, int i, float value);

    ANET_BACKEND_API float   anet_get_f32_nd(const struct anet_tensor * tensor, int i0, int i1, int i2, int i3);
    ANET_BACKEND_API void    anet_set_f32_nd(const struct anet_tensor * tensor, int i0, int i1, int i2, int i3, float value);

    ANET_BACKEND_API struct anet_threadpool *      anet_threadpool_new           (struct anet_threadpool_params  * params);
    ANET_BACKEND_API void                          anet_threadpool_free          (struct anet_threadpool * threadpool);
    ANET_BACKEND_API int                           anet_threadpool_get_n_threads (struct anet_threadpool * threadpool);
    ANET_BACKEND_API void                          anet_threadpool_pause         (struct anet_threadpool * threadpool);
    ANET_BACKEND_API void                          anet_threadpool_resume        (struct anet_threadpool * threadpool);

    // anet_graph_plan() has to be called before anet_graph_compute()
    // when plan.work_size > 0, caller must allocate memory for plan.work_data
    ANET_BACKEND_API struct anet_cplan anet_graph_plan(
                  const struct anet_cgraph * cgraph,
                                       int   n_threads, /* = ANET_DEFAULT_N_THREADS */
                    struct anet_threadpool * threadpool /* = NULL */ );
    ANET_BACKEND_API enum anet_status  anet_graph_compute(struct anet_cgraph * cgraph, struct anet_cplan * cplan);

    // same as anet_graph_compute() but the work data is allocated as a part of the context
    // note: the drawback of this API is that you must have ensured that the context has enough memory for the work data
    ANET_BACKEND_API enum anet_status  anet_graph_compute_with_ctx(struct anet_context * ctx, struct anet_cgraph * cgraph, int n_threads);

    //
    // system info
    //

    // x86
    ANET_BACKEND_API int anet_cpu_has_sse3       (void);
    ANET_BACKEND_API int anet_cpu_has_ssse3      (void);
    ANET_BACKEND_API int anet_cpu_has_avx        (void);
    ANET_BACKEND_API int anet_cpu_has_avx_vnni   (void);
    ANET_BACKEND_API int anet_cpu_has_avx2       (void);
    ANET_BACKEND_API int anet_cpu_has_bmi2       (void);
    ANET_BACKEND_API int anet_cpu_has_f16c       (void);
    ANET_BACKEND_API int anet_cpu_has_fma        (void);
    ANET_BACKEND_API int anet_cpu_has_avx512     (void);
    ANET_BACKEND_API int anet_cpu_has_avx512_vbmi(void);
    ANET_BACKEND_API int anet_cpu_has_avx512_vnni(void);
    ANET_BACKEND_API int anet_cpu_has_avx512_bf16(void);
    ANET_BACKEND_API int anet_cpu_has_amx_int8   (void);
    // ARM
    ANET_BACKEND_API int anet_cpu_has_neon       (void);
    ANET_BACKEND_API int anet_cpu_has_arm_fma    (void);
    ANET_BACKEND_API int anet_cpu_has_fp16_va    (void);
    ANET_BACKEND_API int anet_cpu_has_dotprod    (void);
    ANET_BACKEND_API int anet_cpu_has_matmul_int8(void);
    ANET_BACKEND_API int anet_cpu_has_sve        (void);
    ANET_BACKEND_API int anet_cpu_get_sve_cnt    (void);  // sve vector length in bytes
    ANET_BACKEND_API int anet_cpu_has_sme        (void);
    ANET_BACKEND_API int anet_cpu_has_sme2       (void);
    // other
    ANET_BACKEND_API int anet_cpu_has_riscv_v    (void);
    ANET_BACKEND_API int anet_cpu_get_rvv_vlen   (void);  // risc-v vector length in bytes
    ANET_BACKEND_API int anet_cpu_has_vsx        (void);
    ANET_BACKEND_API int anet_cpu_has_vxe        (void);
    ANET_BACKEND_API int anet_cpu_has_wasm_simd  (void);
    ANET_BACKEND_API int anet_cpu_has_sgemm  (void);

    // Internal types and functions exposed for tests and benchmarks

    typedef void (*anet_vec_dot_t)  (int n, float * ANET_RESTRICT s, size_t bs, const void * ANET_RESTRICT x, size_t bx,
                                       const void * ANET_RESTRICT y, size_t by, int nrc);

    struct anet_type_traits_cpu {
        anet_from_float_t        from_float;
        anet_vec_dot_t           vec_dot;
        enum anet_type           vec_dot_type;
        int64_t                  nrows; // number of rows to process simultaneously
    };

    ANET_BACKEND_API const struct anet_type_traits_cpu * anet_get_type_traits_cpu(enum anet_type type);

    ANET_BACKEND_API void anet_cpu_init(void);

    //
    // CPU backend
    //

    ANET_BACKEND_API anet_backend_t anet_backend_cpu_init(void);

    ANET_BACKEND_API bool anet_backend_is_cpu                (anet_backend_t backend);
    ANET_BACKEND_API void anet_backend_cpu_set_n_threads     (anet_backend_t backend_cpu, int n_threads);
    ANET_BACKEND_API void anet_backend_cpu_set_threadpool    (anet_backend_t backend_cpu, anet_threadpool_t threadpool);
    ANET_BACKEND_API void anet_backend_cpu_set_abort_callback(anet_backend_t backend_cpu, anet_abort_callback abort_callback, void * abort_callback_data);

    ANET_BACKEND_API void anet_backend_cpu_set_use_ref(anet_backend_t backend_cpu, bool use_ref);

    ANET_BACKEND_API anet_backend_reg_t anet_backend_cpu_reg(void);

    ANET_BACKEND_API void anet_cpu_fp32_to_fp32(const float *,       float *, int64_t);
    ANET_BACKEND_API void anet_cpu_fp32_to_i32 (const float *,     int32_t *, int64_t);
    ANET_BACKEND_API void anet_cpu_fp32_to_fp16(const float *, anet_fp16_t *, int64_t);
    ANET_BACKEND_API void anet_cpu_fp16_to_fp32(const anet_fp16_t *, float *, int64_t);
    ANET_BACKEND_API void anet_cpu_fp32_to_bf16(const float *, anet_bf16_t *, int64_t);
    ANET_BACKEND_API void anet_cpu_bf16_to_fp32(const anet_bf16_t *, float *, int64_t);

#ifdef __cplusplus
}
#endif
