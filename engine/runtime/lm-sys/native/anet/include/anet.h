#pragma once

#ifdef ANET_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__) && !defined(ANET_IS_DEVICE_COMPILE)
#        ifdef ANET_BUILD
#            define ANET_API __declspec(dllexport) extern
#        else
#            define ANET_API __declspec(dllimport) extern
#        endif
#    else
#        define ANET_API __attribute__ ((visibility ("default"))) extern
#    endif
#else
#    define ANET_API extern
#endif

// TODO: support for clang
#ifdef __GNUC__
#    define ANET_DEPRECATED(func, hint) func __attribute__((deprecated(hint)))
#elif defined(_MSC_VER)
#    define ANET_DEPRECATED(func, hint) __declspec(deprecated(hint)) func
#else
#    define ANET_DEPRECATED(func, hint) func
#endif

#ifndef __GNUC__
#    define ANET_ATTRIBUTE_FORMAT(...)
#elif defined(__MINGW32__) && !defined(__clang__)
#    define ANET_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#else
#    define ANET_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#endif

#if defined(_WIN32) && !defined(_WIN32_WINNT)
#    define _WIN32_WINNT 0x0A00
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define ANET_FILE_MAGIC         0x67676d6c // "anet"
#define ANET_FILE_VERSION       2

#define ANET_QNT_VERSION        2    // bump this on quantization format changes
#define ANET_QNT_VERSION_FACTOR 1000 // do not change this

#define ANET_MAX_DIMS           4
#define ANET_MAX_PARAMS         2048
#define ANET_MAX_SRC            10
#define ANET_MAX_N_THREADS      512
#define ANET_MAX_OP_PARAMS      64

#ifndef ANET_MAX_NAME
#   define ANET_MAX_NAME        64
#endif

#define ANET_DEFAULT_N_THREADS  4
#define ANET_DEFAULT_GRAPH_SIZE 2048

#if UINTPTR_MAX == 0xFFFFFFFF
    #define ANET_MEM_ALIGN 4
#elif defined(__EMSCRIPTEN__)
// emscripten uses max_align_t == 8, so we need ANET_MEM_ALIGN == 8 for 64-bit wasm.
// (for 32-bit wasm, the first conditional is true and ANET_MEM_ALIGN stays 4.)
    #define ANET_MEM_ALIGN 8
#else
    #define ANET_MEM_ALIGN 16
#endif

#define ANET_EXIT_SUCCESS 0
#define ANET_EXIT_ABORTED 1

// TODO: convert to enum
#define ANET_ROPE_TYPE_NORMAL 0
#define ANET_ROPE_TYPE_NEOX   2
#define ANET_ROPE_TYPE_MROPE  8
#define ANET_ROPE_TYPE_VISION 24
#define ANET_ROPE_TYPE_IMROPE 40 // binary: 101000

#define ANET_MROPE_SECTIONS   4

#define ANET_UNUSED(x) (void)(x)
#ifdef __CUDACC__
template<typename... Args>
__host__ __device__ constexpr inline void anet_unused_vars_impl(Args&&...) noexcept {}
#define ANET_UNUSED_VARS(...) anet_unused_vars_impl(__VA_ARGS__)
#else
#define ANET_UNUSED_VARS(...) do { (void)sizeof((__VA_ARGS__, 0)); } while(0)
#endif // __CUDACC__

#define ANET_PAD(x, n) (((x) + (n) - 1) & ~((n) - 1))

#ifndef NDEBUG
#   define ANET_UNREACHABLE() do { fprintf(stderr, "statement should be unreachable\n"); abort(); } while(0)
#elif defined(__GNUC__)
#   define ANET_UNREACHABLE() __builtin_unreachable()
#elif defined(_MSC_VER)
#   define ANET_UNREACHABLE() __assume(0)
#else
#   define ANET_UNREACHABLE() ((void) 0)
#endif

#ifdef __cplusplus
#   define ANET_NORETURN [[noreturn]]
#elif defined(_MSC_VER)
#   define ANET_NORETURN __declspec(noreturn)
#else
#   define ANET_NORETURN _Noreturn
#endif

#define ANET_ABORT(...) anet_abort(__FILE__, __LINE__, __VA_ARGS__)
#define ANET_ASSERT(x) if (!(x)) ANET_ABORT("ANET_ASSERT(%s) failed", #x)

// used to copy the number of elements and stride in bytes of tensors into local variables.
// main purpose is to reduce code duplication and improve readability.
//
// example:
//
//    ANET_TENSOR_LOCALS(int64_t, ne1, src1, ne);
//    ANET_TENSOR_LOCALS(size_t,  nb1, src1, nb);
//
#define ANET_TENSOR_LOCALS_1(type, prefix, pointer, array) \
    const type prefix##0 = (pointer) ? (pointer)->array[0] : 0; \
    ANET_UNUSED(prefix##0);
#define ANET_TENSOR_LOCALS_2(type, prefix, pointer, array) \
    ANET_TENSOR_LOCALS_1    (type, prefix, pointer, array) \
    const type prefix##1 = (pointer) ? (pointer)->array[1] : 0; \
    ANET_UNUSED(prefix##1);
#define ANET_TENSOR_LOCALS_3(type, prefix, pointer, array) \
    ANET_TENSOR_LOCALS_2    (type, prefix, pointer, array) \
    const type prefix##2 = (pointer) ? (pointer)->array[2] : 0; \
    ANET_UNUSED(prefix##2);
#define ANET_TENSOR_LOCALS(type, prefix, pointer, array) \
    ANET_TENSOR_LOCALS_3  (type, prefix, pointer, array) \
    const type prefix##3 = (pointer) ? (pointer)->array[3] : 0; \
    ANET_UNUSED(prefix##3);

#define ANET_TENSOR_UNARY_OP_LOCALS \
    ANET_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    ANET_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    ANET_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    ANET_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define ANET_TENSOR_BINARY_OP_LOCALS \
    ANET_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    ANET_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    ANET_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    ANET_TENSOR_LOCALS(size_t,  nb1, src1, nb) \
    ANET_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    ANET_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define ANET_TENSOR_TERNARY_OP_LOCALS \
    ANET_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    ANET_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    ANET_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    ANET_TENSOR_LOCALS(size_t,  nb1, src1, nb) \
    ANET_TENSOR_LOCALS(int64_t, ne2, src2, ne) \
    ANET_TENSOR_LOCALS(size_t,  nb2, src2, nb) \
    ANET_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    ANET_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define ANET_TENSOR_BINARY_OP_LOCALS01 \
    ANET_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    ANET_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    ANET_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    ANET_TENSOR_LOCALS(size_t,  nb1, src1, nb)

#ifdef  __cplusplus
extern "C" {
#endif

    // Function type used in fatal error callbacks
    typedef void (*anet_abort_callback_t)(const char * error_message);

    // Set the abort callback (passing null will restore original abort functionality: printing a message to stdout)
    // Returns the old callback for chaining
    ANET_API anet_abort_callback_t anet_set_abort_callback(anet_abort_callback_t callback);

    ANET_NORETURN ANET_ATTRIBUTE_FORMAT(3, 4)
    ANET_API void anet_abort(const char * file, int line, const char * fmt, ...);

    enum anet_status {
        ANET_STATUS_ALLOC_FAILED = -2,
        ANET_STATUS_FAILED = -1,
        ANET_STATUS_SUCCESS = 0,
        ANET_STATUS_ABORTED = 1,
    };

    // get anet_status name string
    ANET_API const char * anet_status_to_string(enum anet_status status);

    // ieee 754-2008 half-precision float16
    // todo: make this not an integral type
    typedef uint16_t anet_fp16_t;
    ANET_API float       anet_fp16_to_fp32(anet_fp16_t);
    ANET_API anet_fp16_t anet_fp32_to_fp16(float);
    ANET_API void        anet_fp16_to_fp32_row(const anet_fp16_t *, float *, int64_t);
    ANET_API void        anet_fp32_to_fp16_row(const float *, anet_fp16_t *, int64_t);

    // google brain half-precision bfloat16
    typedef struct { uint16_t bits; } anet_bf16_t;
    ANET_API anet_bf16_t anet_fp32_to_bf16(float);
    ANET_API float       anet_bf16_to_fp32(anet_bf16_t);  // consider just doing << 16
    ANET_API void        anet_bf16_to_fp32_row(const anet_bf16_t *, float *, int64_t);
    ANET_API void        anet_fp32_to_bf16_row_ref(const float *, anet_bf16_t *, int64_t);
    ANET_API void        anet_fp32_to_bf16_row(const float *, anet_bf16_t *, int64_t);

    typedef struct { uint8_t bits; } anet_fp8_e4m3_t;

    struct anet_object;
    struct anet_context;
    struct anet_cgraph;

    // note: always add types at the end of the enum to keep backward compatibility
    enum anet_type {
        ANET_TYPE_F32     = 0,
        ANET_TYPE_F16     = 1,
        ANET_TYPE_Q4_0    = 2,
        ANET_TYPE_Q4_1    = 3,
        // ANET_TYPE_Q4_2 = 4, support has been removed
        // ANET_TYPE_Q4_3 = 5, support has been removed
        ANET_TYPE_Q5_0    = 6,
        ANET_TYPE_Q5_1    = 7,
        ANET_TYPE_Q8_0    = 8,
        ANET_TYPE_Q8_1    = 9,
        ANET_TYPE_Q2_K    = 10,
        ANET_TYPE_Q3_K    = 11,
        ANET_TYPE_Q4_K    = 12,
        ANET_TYPE_Q5_K    = 13,
        ANET_TYPE_Q6_K    = 14,
        ANET_TYPE_Q8_K    = 15,
        ANET_TYPE_IQ2_XXS = 16,
        ANET_TYPE_IQ2_XS  = 17,
        ANET_TYPE_IQ3_XXS = 18,
        ANET_TYPE_IQ1_S   = 19,
        ANET_TYPE_IQ4_NL  = 20,
        ANET_TYPE_IQ3_S   = 21,
        ANET_TYPE_IQ2_S   = 22,
        ANET_TYPE_IQ4_XS  = 23,
        ANET_TYPE_I8      = 24,
        ANET_TYPE_I16     = 25,
        ANET_TYPE_I32     = 26,
        ANET_TYPE_I64     = 27,
        ANET_TYPE_F64     = 28,
        ANET_TYPE_IQ1_M   = 29,
        ANET_TYPE_BF16    = 30,
        // ANET_TYPE_Q4_0_4_4 = 31, support has been removed from gguf files
        // ANET_TYPE_Q4_0_4_8 = 32,
        // ANET_TYPE_Q4_0_8_8 = 33,
        ANET_TYPE_TQ1_0   = 34,
        ANET_TYPE_TQ2_0   = 35,
        // ANET_TYPE_IQ4_NL_4_4 = 36,
        // ANET_TYPE_IQ4_NL_4_8 = 37,
        // ANET_TYPE_IQ4_NL_8_8 = 38,
        ANET_TYPE_MXFP4   = 39, // MXFP4 (1 block)
        ANET_TYPE_NVFP4   = 40, // NVFP4 (4 blocks, E4M3 scale)
        ANET_TYPE_Q1_0    = 41,
        ANET_TYPE_Q2_0    = 42,
        ANET_TYPE_F8_E4M3 = 43,
        ANET_TYPE_PTQ1_0  = 143, // ternary, group 128
        ANET_TYPE_COUNT   = 144,
    };

    // [TAG_ANET_PREC]
    // this enum is used to declare the allowed numerical precision/data-types types that can be used during the compute of an op
    // the declared types can be:
    //  - result accumulation type
    //  - source tensor data representation type
    //  - etc.
    // the precision parameters are stored as anet_tensor.op_params to the respective ops
    enum anet_prec {
        ANET_PREC_UNDEFINED = 0,
        ANET_PREC_F32       = 10,
        ANET_PREC_BF16      = 15,
        ANET_PREC_F16       = 20,
        ANET_PREC_Q8        = 30,
        ANET_PREC_Q4        = 40,
    };

    // op hint
    enum anet_op_hint {
        ANET_HINT_NONE             = 0,
        ANET_HINT_SRC0_IS_HADAMARD = 1,
    };

    // model file types
    // [DEPRECATED] will be removed in v2 [TAG_ANET_VERSION_MAJOR_UPDATE]
    enum anet_ftype {
        ANET_FTYPE_UNKNOWN        = -1,
        ANET_FTYPE_ALL_F32        = 0,
        ANET_FTYPE_MOSTLY_F16     = 1,  // except 1d tensors
        ANET_FTYPE_MOSTLY_Q4_0    = 2,  // except 1d tensors
        ANET_FTYPE_MOSTLY_Q4_1    = 3,  // except 1d tensors
        ANET_FTYPE_MOSTLY_Q4_1_SOME_F16 = 4, // tok_embeddings.weight and output.weight are F16
        ANET_FTYPE_MOSTLY_Q8_0    = 7,  // except 1d tensors
        ANET_FTYPE_MOSTLY_Q5_0    = 8,  // except 1d tensors
        ANET_FTYPE_MOSTLY_Q5_1    = 9,  // except 1d tensors
        ANET_FTYPE_MOSTLY_Q2_K    = 10, // except 1d tensors
        ANET_FTYPE_MOSTLY_Q3_K    = 11, // except 1d tensors
        ANET_FTYPE_MOSTLY_Q4_K    = 12, // except 1d tensors
        ANET_FTYPE_MOSTLY_Q5_K    = 13, // except 1d tensors
        ANET_FTYPE_MOSTLY_Q6_K    = 14, // except 1d tensors
        ANET_FTYPE_MOSTLY_IQ2_XXS = 15, // except 1d tensors
        ANET_FTYPE_MOSTLY_IQ2_XS  = 16, // except 1d tensors
        ANET_FTYPE_MOSTLY_IQ3_XXS = 17, // except 1d tensors
        ANET_FTYPE_MOSTLY_IQ1_S   = 18, // except 1d tensors
        ANET_FTYPE_MOSTLY_IQ4_NL  = 19, // except 1d tensors
        ANET_FTYPE_MOSTLY_IQ3_S   = 20, // except 1d tensors
        ANET_FTYPE_MOSTLY_IQ2_S   = 21, // except 1d tensors
        ANET_FTYPE_MOSTLY_IQ4_XS  = 22, // except 1d tensors
        ANET_FTYPE_MOSTLY_IQ1_M   = 23, // except 1d tensors
        ANET_FTYPE_MOSTLY_BF16    = 24, // except 1d tensors
        ANET_FTYPE_MOSTLY_MXFP4   = 25, // except 1d tensors
        ANET_FTYPE_MOSTLY_NVFP4   = 26, // except 1d tensors
        ANET_FTYPE_MOSTLY_Q1_0    = 27, // except 1d tensors
        ANET_FTYPE_MOSTLY_Q2_0    = 28, // except 1d tensors
        ANET_FTYPE_MOSTLY_F8_E4M3 = 29, // except 1d tensors
        ANET_FTYPE_MOSTLY_PTQ1_0  = 129, // except 1d tensors
    };

    // available tensor operations:
    // note: add new entries at the end of the enum. reorder (if needed) upon major version bumps [TAG_ANET_VERSION_MAJOR_UPDATE]
    enum anet_op {
        ANET_OP_NONE = 0,

        ANET_OP_DUP,
        ANET_OP_ADD,
        ANET_OP_ADD_ID,
        ANET_OP_ACC,
        ANET_OP_SUB,
        ANET_OP_MUL,
        ANET_OP_DIV,
        ANET_OP_SQR,
        ANET_OP_SQRT,
        ANET_OP_LOG,
        ANET_OP_SIN,
        ANET_OP_COS,
        ANET_OP_SUM,
        ANET_OP_SUM_ROWS,
        ANET_OP_CUMSUM,
        ANET_OP_MEAN,
        ANET_OP_ARGMAX,
        ANET_OP_COUNT_EQUAL,
        ANET_OP_REPEAT,
        ANET_OP_REPEAT_BACK,
        ANET_OP_CONCAT,
        ANET_OP_SILU_BACK,
        ANET_OP_NORM, // normalize
        ANET_OP_RMS_NORM,
        ANET_OP_RMS_NORM_BACK,
        ANET_OP_GROUP_NORM,
        ANET_OP_L2_NORM,

        ANET_OP_MUL_MAT,
        ANET_OP_MUL_MAT_ID,
        ANET_OP_OUT_PROD,

        ANET_OP_SCALE,
        ANET_OP_SET,
        ANET_OP_CPY,
        ANET_OP_CONT,
        ANET_OP_RESHAPE,
        ANET_OP_VIEW,
        ANET_OP_PERMUTE,
        ANET_OP_TRANSPOSE,
        ANET_OP_GET_ROWS,
        ANET_OP_GET_ROWS_BACK,
        ANET_OP_SET_ROWS,
        ANET_OP_DIAG,
        ANET_OP_SOFT_MAX,
        ANET_OP_SOFT_MAX_BACK,
        ANET_OP_ROPE,
        ANET_OP_ROPE_BACK,
        ANET_OP_CLAMP,
        ANET_OP_CONV_TRANSPOSE_1D,
        ANET_OP_IM2COL,
        ANET_OP_IM2COL_BACK,
        ANET_OP_IM2COL_3D,
        ANET_OP_COL2IM_1D,
        ANET_OP_CONV_2D,
        ANET_OP_CONV_3D,
        ANET_OP_CONV_2D_DW,
        ANET_OP_CONV_TRANSPOSE_2D,
        ANET_OP_POOL_1D,
        ANET_OP_POOL_2D,
        ANET_OP_POOL_2D_BACK,
        ANET_OP_UPSCALE,
        ANET_OP_PAD,
        ANET_OP_PAD_REFLECT_1D,
        ANET_OP_ROLL,
        ANET_OP_ARANGE,
        ANET_OP_TIMESTEP_EMBEDDING,
        ANET_OP_ARGSORT,
        ANET_OP_TOP_K,
        ANET_OP_LEAKY_RELU,
        ANET_OP_TRI,
        ANET_OP_FILL,

        ANET_OP_FLASH_ATTN_EXT,
        ANET_OP_FLASH_ATTN_BACK,
        ANET_OP_SSM_CONV,
        ANET_OP_SSM_SCAN,
        ANET_OP_WIN_PART,
        ANET_OP_WIN_UNPART,
        ANET_OP_GET_REL_POS,
        ANET_OP_ADD_REL_POS,
        ANET_OP_RWKV_WKV6,
        ANET_OP_GATED_LINEAR_ATTN,
        ANET_OP_RWKV_WKV7,
        ANET_OP_SOLVE_TRI,
        ANET_OP_GATED_DELTA_NET,
        ANET_OP_LIGHTNING_INDEXER,
        ANET_OP_DSV4_HC_COMB,
        ANET_OP_DSV4_HC_PRE,
        ANET_OP_DSV4_HC_POST,
        ANET_OP_TOP_K_MASK,

        ANET_OP_UNARY,

        ANET_OP_MAP_CUSTOM1,
        ANET_OP_MAP_CUSTOM2,
        ANET_OP_MAP_CUSTOM3,

        ANET_OP_CUSTOM,

        ANET_OP_CROSS_ENTROPY_LOSS,
        ANET_OP_CROSS_ENTROPY_LOSS_BACK,
        ANET_OP_OPT_STEP_ADAMW,
        ANET_OP_OPT_STEP_SGD,

        ANET_OP_GLU,

        ANET_OP_SLEEP,

        ANET_OP_SIGMOID_BACK,

        ANET_OP_COUNT,
    };

    enum anet_unary_op {
        ANET_UNARY_OP_ABS,
        ANET_UNARY_OP_SGN,
        ANET_UNARY_OP_NEG,
        ANET_UNARY_OP_STEP,
        ANET_UNARY_OP_TANH,
        ANET_UNARY_OP_ELU,
        ANET_UNARY_OP_RELU,
        ANET_UNARY_OP_SIGMOID,
        ANET_UNARY_OP_GELU,
        ANET_UNARY_OP_GELU_QUICK,
        ANET_UNARY_OP_SILU,
        ANET_UNARY_OP_HARDSWISH,
        ANET_UNARY_OP_HARDSIGMOID,
        ANET_UNARY_OP_EXP,
        ANET_UNARY_OP_EXPM1,
        ANET_UNARY_OP_SOFTPLUS,
        ANET_UNARY_OP_GELU_ERF,
        ANET_UNARY_OP_XIELU,
        ANET_UNARY_OP_FLOOR,
        ANET_UNARY_OP_CEIL,
        ANET_UNARY_OP_ROUND,
        ANET_UNARY_OP_TRUNC,

        ANET_UNARY_OP_COUNT,
    };

    enum anet_glu_op {
        ANET_GLU_OP_REGLU,
        ANET_GLU_OP_GEGLU,
        ANET_GLU_OP_SWIGLU,
        ANET_GLU_OP_SWIGLU_OAI,
        ANET_GLU_OP_GEGLU_ERF,
        ANET_GLU_OP_GEGLU_QUICK,
        ANET_GLU_OP_SWIGLU_CLAMP,

        ANET_GLU_OP_COUNT,
    };

    enum anet_object_type {
        ANET_OBJECT_TYPE_TENSOR,
        ANET_OBJECT_TYPE_GRAPH,
        ANET_OBJECT_TYPE_WORK_BUFFER
    };

    enum anet_log_level {
        ANET_LOG_LEVEL_NONE  = 0,
        ANET_LOG_LEVEL_DEBUG = 1,
        ANET_LOG_LEVEL_INFO  = 2,
        ANET_LOG_LEVEL_WARN  = 3,
        ANET_LOG_LEVEL_ERROR = 4,
        ANET_LOG_LEVEL_CONT  = 5, // continue previous log
    };

    // this tensor...
    enum anet_tensor_flag {
        ANET_TENSOR_FLAG_INPUT   =  1, // ...is an input for the ANET compute graph
        ANET_TENSOR_FLAG_OUTPUT  =  2, // ...is an output for the ANET compute graph
        ANET_TENSOR_FLAG_PARAM   =  4, // ...contains trainable parameters
        ANET_TENSOR_FLAG_LOSS    =  8, // ...defines loss for numerical optimization (multiple loss tensors add up)
        ANET_TENSOR_FLAG_COMPUTE = 16, // ...must be computed
    };

    enum anet_tri_type {
        ANET_TRI_TYPE_UPPER_DIAG = 0,
        ANET_TRI_TYPE_UPPER      = 1,
        ANET_TRI_TYPE_LOWER_DIAG = 2,
        ANET_TRI_TYPE_LOWER      = 3,
    };

    struct anet_init_params {
        // memory pool
        size_t mem_size;   // bytes
        void * mem_buffer; // if NULL, memory will be allocated internally
        bool   no_alloc;   // don't allocate memory for the tensor data
    };

    // n-dimensional tensor
    struct anet_tensor {
        enum anet_type type;

        struct anet_backend_buffer * buffer;

        int64_t ne[ANET_MAX_DIMS]; // number of elements
        size_t  nb[ANET_MAX_DIMS]; // stride in bytes:
                                   // nb[0] = anet_type_size(type)
                                   // nb[1] = nb[0]   * (ne[0] / anet_blck_size(type)) + padding
                                   // nb[i] = nb[i-1] * ne[i-1]

        // compute data
        enum anet_op op;

        // op params - allocated as int32_t for alignment
        int32_t op_params[ANET_MAX_OP_PARAMS / sizeof(int32_t)];

        int32_t flags;

        struct anet_tensor * src[ANET_MAX_SRC];

        // source tensor and offset for views
        struct anet_tensor * view_src;
        size_t               view_offs;

        void * data;

        char name[ANET_MAX_NAME];

        void * extra; // extra things e.g. for anet-cuda.cu

        char padding[8];
    };

    static const size_t ANET_TENSOR_SIZE = sizeof(struct anet_tensor);

    typedef struct anet_tensor * anet_tensor_t;

    // Abort callback
    // If not NULL, called before anet computation
    // If it returns true, the computation is aborted
    typedef bool (*anet_abort_callback)(void * data);


    //
    // GUID
    //

    // GUID types
    typedef uint8_t anet_guid[16];
    typedef anet_guid * anet_guid_t;

    ANET_API bool anet_guid_matches(anet_guid_t guid_a, anet_guid_t guid_b);

    // misc

    ANET_API const char * anet_version(void);
    ANET_API const char * anet_commit(void);

    ANET_API void    anet_time_init(void); // call this once at the beginning of the program
    ANET_API int64_t anet_time_ms(void);
    ANET_API int64_t anet_time_us(void);
    ANET_API int64_t anet_cycles(void);
    ANET_API int64_t anet_cycles_per_ms(void);

    // accepts a UTF-8 path, even on Windows
    ANET_API FILE *  anet_fopen(const char * fname, const char * mode);

    ANET_API void    anet_print_object (const struct anet_object * obj);
    ANET_API void    anet_print_objects(const struct anet_context * ctx);

    ANET_API int64_t anet_nelements (const struct anet_tensor * tensor);
    ANET_API int64_t anet_nrows     (const struct anet_tensor * tensor);
    ANET_API size_t  anet_nbytes    (const struct anet_tensor * tensor);
    ANET_API size_t  anet_nbytes_pad(const struct anet_tensor * tensor); // same as anet_nbytes() but padded to ANET_MEM_ALIGN

    ANET_API int64_t anet_blck_size(enum anet_type type);
    ANET_API size_t  anet_type_size(enum anet_type type);             // size in bytes for all elements in a block
    ANET_API size_t  anet_row_size (enum anet_type type, int64_t ne); // size in bytes for all elements in a row

    ANET_API const char * anet_type_name(enum anet_type type);
    ANET_API const char * anet_op_name  (enum anet_op   op);
    ANET_API const char * anet_op_symbol(enum anet_op   op);

    ANET_API const char * anet_unary_op_name(enum anet_unary_op op);
    ANET_API const char * anet_glu_op_name(enum anet_glu_op op);
    ANET_API const char * anet_op_desc(const struct anet_tensor * t); // unary or op name

    ANET_API size_t  anet_element_size(const struct anet_tensor * tensor);

    ANET_API bool    anet_is_quantized(enum anet_type type);
    ANET_API bool    anet_needs_scale(enum anet_type type);

    // TODO: temporary until model loading of anet examples is refactored
    ANET_API enum anet_type anet_ftype_to_anet_type(enum anet_ftype ftype);

    ANET_API bool anet_is_transposed(const struct anet_tensor * tensor);
    ANET_API bool anet_is_permuted  (const struct anet_tensor * tensor);
    ANET_API bool anet_is_empty     (const struct anet_tensor * tensor);
    ANET_API bool anet_is_view      (const struct anet_tensor * tensor);
    ANET_API bool anet_is_scalar    (const struct anet_tensor * tensor);
    ANET_API bool anet_is_vector    (const struct anet_tensor * tensor);
    ANET_API bool anet_is_matrix    (const struct anet_tensor * tensor);
    ANET_API bool anet_is_3d        (const struct anet_tensor * tensor);
    ANET_API int  anet_n_dims       (const struct anet_tensor * tensor); // returns 1 for scalars

    // returns whether the tensor elements can be iterated over with a flattened index (no gaps, no permutation)
    ANET_API bool anet_is_contiguous  (const struct anet_tensor * tensor);
    ANET_API bool anet_is_contiguous_0(const struct anet_tensor * tensor); // same as anet_is_contiguous()
    ANET_API bool anet_is_contiguous_1(const struct anet_tensor * tensor); // contiguous for dims >= 1
    ANET_API bool anet_is_contiguous_2(const struct anet_tensor * tensor); // contiguous for dims >= 2

    ANET_API bool anet_is_contiguous_to_1(const struct anet_tensor * tensor); // contiguous for dims < 1
    ANET_API bool anet_is_contiguous_to_2(const struct anet_tensor * tensor); // contiguous for dims < 2
    ANET_API bool anet_is_contiguous_to_3(const struct anet_tensor * tensor); // contiguous for dims < 3

    // returns whether the tensor elements are allocated as one contiguous block of memory (no gaps, but permutation ok)
    ANET_API bool anet_is_contiguously_allocated(const struct anet_tensor * tensor);

    // true for tensor that is stored in memory as CxWxHxN and has been permuted to WxHxCxN
    ANET_API bool anet_is_contiguous_channels(const struct anet_tensor * tensor);

    // true if the elements in dimension 0 are contiguous, or there is just 1 block of elements
    ANET_API bool anet_is_contiguous_rows(const struct anet_tensor * tensor);

    ANET_API bool anet_are_same_shape (const struct anet_tensor * t0, const struct anet_tensor * t1);
    ANET_API bool anet_are_same_stride(const struct anet_tensor * t0, const struct anet_tensor * t1);

    ANET_API bool anet_can_repeat(const struct anet_tensor * t0, const struct anet_tensor * t1);

    // use this to compute the memory overhead of a tensor
    ANET_API size_t anet_tensor_overhead(void);

    ANET_API bool anet_validate_row_data(enum anet_type type, const void * data, size_t nbytes);

    // main

    ANET_API struct anet_context * anet_init (struct anet_init_params params);
    ANET_API void                  anet_reset(struct anet_context * ctx);
    ANET_API void                  anet_free (struct anet_context * ctx);

    ANET_API size_t  anet_used_mem(const struct anet_context * ctx);

    ANET_API bool    anet_get_no_alloc(struct anet_context * ctx);
    ANET_API void    anet_set_no_alloc(struct anet_context * ctx, bool no_alloc);

    ANET_API void *  anet_get_mem_buffer     (const struct anet_context * ctx);
    ANET_API size_t  anet_get_mem_size       (const struct anet_context * ctx);
    ANET_API size_t  anet_get_max_tensor_size(const struct anet_context * ctx);

    // type of the results of the ops that compute new activations, for now only MUL_MAT and MUL_MAT_ID
    // anet_conv_1d, anet_conv_2d, anet_conv_3d and their _dw variants are built on MUL_MAT, so their results follow it too
    // ANET_TYPE_F32 (default) or ANET_TYPE_BF16; to keep one op in F32, set F32 before it and set the type back after it
    // not every backend supports a BF16 result or every op that reads one: check with anet_backend_dev_supports_op before using BF16
    ANET_API void           anet_set_compute_type(struct anet_context * ctx, enum anet_type type);
    ANET_API enum anet_type anet_get_compute_type(const struct anet_context * ctx);

    // change the result type of one MUL_MAT or MUL_MAT_ID op to ANET_TYPE_F32 or ANET_TYPE_BF16, for example to keep the logits in F32 in a context whose compute type is BF16:
    //
    //   struct anet_tensor * logits = anet_mul_mat(ctx, output, cur); // BF16 result
    //   anet_set_type(logits, ANET_TYPE_F32);                         // F32 result
    //
    // call it right after creating the op, before the result is used as an input: later ops take their types when they are created
    // the result must not have memory yet (no_alloc context) and must not be a view
    ANET_API void anet_set_type(struct anet_tensor * tensor, enum anet_type type);

    ANET_API struct anet_tensor * anet_new_tensor(
            struct anet_context * ctx,
            enum   anet_type type,
            int    n_dims,
            const int64_t *ne);

    ANET_API struct anet_tensor * anet_new_tensor_1d(
            struct anet_context * ctx,
            enum   anet_type type,
            int64_t ne0);

    ANET_API struct anet_tensor * anet_new_tensor_2d(
            struct anet_context * ctx,
            enum   anet_type type,
            int64_t ne0,
            int64_t ne1);

    ANET_API struct anet_tensor * anet_new_tensor_3d(
            struct anet_context * ctx,
            enum   anet_type type,
            int64_t ne0,
            int64_t ne1,
            int64_t ne2);

    ANET_API struct anet_tensor * anet_new_tensor_4d(
            struct anet_context * ctx,
            enum   anet_type type,
            int64_t ne0,
            int64_t ne1,
            int64_t ne2,
            int64_t ne3);

    ANET_API void * anet_new_buffer(struct anet_context * ctx, size_t nbytes);

    ANET_API struct anet_tensor * anet_dup_tensor (struct anet_context * ctx, const struct anet_tensor * src);
    ANET_API struct anet_tensor * anet_view_tensor(struct anet_context * ctx, struct anet_tensor * src);

    // Context tensor enumeration and lookup
    ANET_API struct anet_tensor * anet_get_first_tensor(const struct anet_context * ctx);
    ANET_API struct anet_tensor * anet_get_next_tensor (const struct anet_context * ctx, struct anet_tensor * tensor);
    ANET_API struct anet_tensor * anet_get_tensor(struct anet_context * ctx, const char * name);

    // Converts a flat index into coordinates
    ANET_API void anet_unravel_index(const struct anet_tensor * tensor, int64_t i, int64_t * i0, int64_t * i1, int64_t * i2, int64_t * i3);

    ANET_API enum anet_unary_op anet_get_unary_op(const struct anet_tensor * tensor);
    ANET_API enum anet_glu_op anet_get_glu_op(const struct anet_tensor * tensor);

    ANET_API void *  anet_get_data    (const struct anet_tensor * tensor);
    ANET_API float * anet_get_data_f32(const struct anet_tensor * tensor);

    ANET_API const char *         anet_get_name   (const struct anet_tensor * tensor);
    ANET_API struct anet_tensor * anet_set_name   (      struct anet_tensor * tensor, const char * name);
    ANET_ATTRIBUTE_FORMAT(2, 3)
    ANET_API struct anet_tensor * anet_format_name(      struct anet_tensor * tensor, const char * fmt, ...);

    // Tensor flags
    ANET_API void anet_set_input(struct anet_tensor * tensor);
    ANET_API void anet_set_output(struct anet_tensor * tensor);
    ANET_API void anet_set_param(struct anet_tensor * tensor);
    ANET_API void anet_set_loss(struct anet_tensor * tensor);

    //
    // operations on tensors with backpropagation
    //

    ANET_API struct anet_tensor * anet_dup(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // in-place, returns view(a)
    ANET_API struct anet_tensor * anet_dup_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_add(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_add_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_add_cast(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            enum   anet_type      type);

    // dst[i0, i1, i2] = a[i0, i1, i2] + b[i0, ids[i1, i2]]
    // an id of -1 adds nothing: dst[i0, i1, i2] = a[i0, i1, i2]
    ANET_API struct anet_tensor * anet_add_id(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            struct anet_tensor  * ids);

    // dst = a
    // view(dst, nb1, nb2, nb3, offset) += b
    // return dst
    ANET_API struct anet_tensor * anet_acc(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset);

    ANET_API struct anet_tensor * anet_acc_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset);

    ANET_API struct anet_tensor * anet_sub(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_sub_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_mul(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_mul_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_div(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_div_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_sqr(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_sqr_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_sqrt(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_sqrt_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_log(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_log_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_expm1(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_expm1_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_softplus(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_softplus_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_sin(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_sin_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_cos(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_cos_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // return scalar
    ANET_API struct anet_tensor * anet_sum(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // sums along rows, with input shape [a,b,c,d] return shape [1,b,c,d]
    ANET_API struct anet_tensor * anet_sum_rows(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_cumsum(
        struct anet_context * ctx,
        struct anet_tensor  * a);

    // mean along rows
    ANET_API struct anet_tensor * anet_mean(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // argmax along rows
    // note: on ties the returned index is implementation-dependent
    ANET_API struct anet_tensor * anet_argmax(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // count number of equal elements in a and b
    ANET_API struct anet_tensor * anet_count_equal(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    // if a is the same shape as b, and a is not parameter, return a
    // otherwise, return a new tensor: repeat(a) to fit in b
    ANET_API struct anet_tensor * anet_repeat(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    // repeat a to the specified shape
    ANET_API struct anet_tensor * anet_repeat_4d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
                       int64_t    ne0,
                       int64_t    ne1,
                       int64_t    ne2,
                       int64_t    ne3);

    // sums repetitions in a into shape of b
    ANET_API struct anet_tensor * anet_repeat_back(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b); // sum up values that are adjacent in dims > 0 instead of repeated with same stride

    // concat a and b along dim
    // used in stable-diffusion
    ANET_API struct anet_tensor * anet_concat(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            int                   dim);

    ANET_API struct anet_tensor * anet_abs(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_abs_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_sgn(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_sgn_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_neg(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_neg_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_step(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_step_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_tanh(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_tanh_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_elu(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_elu_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_relu(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_leaky_relu(
            struct anet_context * ctx,
            struct anet_tensor  * a, float negative_slope, bool inplace);

    ANET_API struct anet_tensor * anet_relu_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_sigmoid(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_sigmoid_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_gelu(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_gelu_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // GELU using erf (error function) when possible
    // some backends may fallback to approximation based on Abramowitz and Stegun formula
    ANET_API struct anet_tensor * anet_gelu_erf(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_gelu_erf_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_gelu_quick(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_gelu_quick_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_silu(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_silu_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // a - dy
    // b - x
    ANET_API struct anet_tensor * anet_silu_back(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    // a - dy
    // b - x
    ANET_API struct anet_tensor * anet_sigmoid_back(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    // hardswish(x) = x * relu6(x + 3) / 6
    ANET_API struct anet_tensor * anet_hardswish(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // hardsigmoid(x) = relu6(x + 3) / 6
    ANET_API struct anet_tensor * anet_hardsigmoid(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_exp(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_exp_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_floor(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_floor_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_ceil(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_ceil_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_round(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_round_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

     /**
     * Truncates the fractional part of each element in the tensor (towards zero).
     * For example: trunc(3.7) = 3.0, trunc(-2.9) = -2.0
     * Similar to std::trunc in C/C++.
     */

    ANET_API struct anet_tensor * anet_trunc(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_trunc_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);



    // xIELU activation function
    // x = x * (c_a(alpha_n) + c_b(alpha_p, beta) * sigmoid(beta * x)) + eps * (x > 0)
    // where c_a = softplus and c_b(a, b) = softplus(a) + b are constraining functions
    // that constrain the positive and negative source alpha values respectively
    ANET_API struct anet_tensor * anet_xielu(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float alpha_n,
            float alpha_p,
            float beta,
            float eps);

    // gated linear unit ops
    // A: n columns, r rows,
    // result is n / 2 columns, r rows,
    // expects gate in second half of row, unless swapped is true
    ANET_API struct anet_tensor * anet_glu(
            struct anet_context * ctx,
             struct anet_tensor * a,
             enum anet_glu_op     op,
             bool                 swapped);

    ANET_API struct anet_tensor * anet_reglu(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_reglu_swapped(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_geglu(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_geglu_swapped(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_swiglu(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_swiglu_swapped(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_geglu_erf(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_geglu_erf_swapped(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_geglu_quick(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    ANET_API struct anet_tensor * anet_geglu_quick_swapped(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // A: n columns, r rows,
    // B: n columns, r rows,
    ANET_API struct anet_tensor * anet_glu_split(
            struct anet_context * ctx,
             struct anet_tensor * a,
             struct anet_tensor * b,
             enum anet_glu_op     op);

    ANET_API struct anet_tensor * anet_reglu_split(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_geglu_split(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_swiglu_split(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_geglu_erf_split(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_geglu_quick_split(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    ANET_API struct anet_tensor * anet_swiglu_oai(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            float                 alpha,
            float                 limit);

    ANET_API struct anet_tensor * anet_swiglu_clamp(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            float                 limit);

    // normalize along rows
    ANET_API struct anet_tensor * anet_norm(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float                 eps);

    ANET_API struct anet_tensor * anet_norm_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float                 eps);

    ANET_API struct anet_tensor * anet_rms_norm(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float                 eps);

    ANET_API struct anet_tensor * anet_rms_norm_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float                 eps);

    // group normalize along ne0*ne1*n_groups
    // used in stable-diffusion
    ANET_API struct anet_tensor * anet_group_norm(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   n_groups,
            float                 eps);

    ANET_API struct anet_tensor * anet_group_norm_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   n_groups,
            float                 eps);

    // l2 normalize along rows
    // used in rwkv v7
    ANET_API struct anet_tensor * anet_l2_norm(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float                 eps);

    ANET_API struct anet_tensor * anet_l2_norm_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float                 eps);

    // a - x
    // b - dy
    ANET_API struct anet_tensor * anet_rms_norm_back(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            float                 eps);

    // [TAG_ANET_PREC]
    // set the minimum required accumulator type for the implementation to use during the compute
    // for example:
    //  - ANET_PREC_F32  - requires accumulation of the results in F32
    //  - ANET_PREC_BF16 - can accumulate the results in BF16, F32
    //  - ANET_PREC_F16  - can accumulate the results in F16, F32
    //  - ANET_PREC_Q8   - not allowed
    //  - ANET_PREC_Q4   - not allowed
    //
    // return false on faliure
    ANET_API bool anet_prec_set_acc(
            struct anet_tensor * a,
            enum anet_prec       prec);

    // [TAG_ANET_PREC]
    // set the smallest rank that the implementation can use to internally convert the src[idx] data to
    // ranks in decreasing order:
    //  - ANET_PREC_F32  - ANET_TYPE_F32
    //  - ANET_PREC_BF16 - ANET_TYPE_BF16
    //  - ANET_PREC_F16  - ANET_TYPE_F16,
    //  - ANET_PREC_Q8   - ANET_TYPE_Q8_0, ANET_TYPE_Q8_1, ANET_TYPE_Q8_K, etc.
    //  - ANET_PREC_Q4   - ANET_TYPE_Q4_0, ANET_TYPE_Q4_1, ANET_TYPE_Q4_K, ANET_TYPE_NVFP4, ANET_TYPE_MXFP4, etc.
    //
    // for example:
    //   - anet_prec_set_src(a, ANET_PREC_Q8, 1):
    //     - allows the implementation to quantize F32, BF16, F16 data of src[1] down to ANET_TYPE_Q8_0
    //     - cannot quantize it down to ANET_TYPE_Q4_0 or ANET_TYPE_NVFP4
    //   - anet_prec_set_src(a, ANET_PREC_Q4, 1):
    //     - allows the implementation to quantize F32, BF16, F16 data of src[1] down to 4-bit datatypes such as ANET_TYPE_Q4_K, ANET_TYPE_NVFP4 etc.
    //
    // return false on faliure
    ANET_API bool anet_prec_set_src(
            struct anet_tensor * a,
            enum anet_prec       prec,
            int                  idx);

    // [TAG_ANET_PREC]
    // get the accumulator / src[idx] precision set by the functions above
    // return ANET_PREC_UNDEFINED when the op does not carry the requested precision
    ANET_API enum anet_prec anet_prec_get_acc(
            const struct anet_tensor * a);

    ANET_API enum anet_prec anet_prec_get_src(
            const struct anet_tensor * a,
            int                        idx);

    // A: k columns, n rows => [ne03, ne02, n, k]
    // B: k columns, m rows  (i.e. we transpose it internally) => [ne03 * x, ne02 * y, m, k]
    // result is n columns, m rows => [ne03 * x, ne02 * y, m, n]
    ANET_API struct anet_tensor * anet_mul_mat(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    // matrix multiplication with optional quantization scales
    // scale_a is F32, either a scalar or one value per output channel.
    // scale_b is an optional F32 scalar, the quantization scale of b.
    // Divide b by the scale before quantization, then multiply the matmul result by the scale.
    ANET_API struct anet_tensor * anet_mul_mat_ext(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            struct anet_tensor  * scale_a,
            struct anet_tensor  * scale_b);

    // change the hint of a matrix multiplication
    ANET_API void anet_mul_mat_set_hint(
            struct anet_tensor * a,
            enum anet_op_hint    hint);

    // indirect matrix multiplication
    // an id of -1 skips the slot and zeroes the matching row of the result
    ANET_API struct anet_tensor * anet_mul_mat_id(
            struct anet_context * ctx,
            struct anet_tensor  * as,
            struct anet_tensor  * b,
            struct anet_tensor  * ids);

    // indirect matrix multiplication with optional quantization scales
    // scale_as: F32, [1], [n_as] or [n_out, n_as], selected by ids
    // scale_b:  F32, [1] or [n_as], selected by ids
    ANET_API struct anet_tensor * anet_mul_mat_id_ext(
            struct anet_context * ctx,
            struct anet_tensor  * as,
            struct anet_tensor  * b,
            struct anet_tensor  * ids,
            struct anet_tensor  * scale_as,
            struct anet_tensor  * scale_b);

    // A: m columns, n rows,
    // B: p columns, n rows,
    // result is m columns, p rows
    ANET_API struct anet_tensor * anet_out_prod(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    //
    // operations on tensors without backpropagation
    //

    ANET_API struct anet_tensor * anet_scale(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float                 s);

    // in-place, returns view(a)
    ANET_API struct anet_tensor * anet_scale_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float                 s);

    // x = s * a + b
    ANET_API struct anet_tensor * anet_scale_bias(
        struct anet_context * ctx,
        struct anet_tensor  * a,
        float                 s,
        float                 b);

    ANET_API struct anet_tensor * anet_scale_bias_inplace(
        struct anet_context * ctx,
        struct anet_tensor  * a,
        float                 s,
        float                 b);

    // b -> view(a,offset,nb1,nb2,3), return modified a
    ANET_API struct anet_tensor * anet_set(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return view(a)
    ANET_API struct anet_tensor * anet_set_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset); // in bytes

    ANET_API struct anet_tensor * anet_set_1d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            size_t                offset); // in bytes

    ANET_API struct anet_tensor * anet_set_1d_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return modified a
    ANET_API struct anet_tensor * anet_set_2d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            size_t                nb1,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return view(a)
    ANET_API struct anet_tensor * anet_set_2d_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            size_t                nb1,
            size_t                offset); // in bytes

    // a -> b, return view(b)
    ANET_API struct anet_tensor * anet_cpy(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    // note: casting from f32 to i32 will discard the fractional part
    ANET_API struct anet_tensor * anet_cast(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            enum   anet_type      type);

    // make contiguous
    ANET_API struct anet_tensor * anet_cont(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // make contiguous, with new shape
    ANET_API struct anet_tensor * anet_cont_1d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0);

    ANET_API struct anet_tensor * anet_cont_2d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0,
            int64_t               ne1);

    ANET_API struct anet_tensor * anet_cont_3d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2);

    ANET_API struct anet_tensor * anet_cont_4d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3);

    // return view(a), b specifies the new shape
    // TODO: when we start computing gradient, make a copy instead of view
    ANET_API struct anet_tensor * anet_reshape(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    // return view(a)
    // TODO: when we start computing gradient, make a copy instead of view
    ANET_API struct anet_tensor * anet_reshape_1d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0);

    ANET_API struct anet_tensor * anet_reshape_2d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0,
            int64_t               ne1);

    // return view(a)
    // TODO: when we start computing gradient, make a copy instead of view
    ANET_API struct anet_tensor * anet_reshape_3d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2);

    ANET_API struct anet_tensor * anet_reshape_4d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3);

    // offset in bytes
    ANET_API struct anet_tensor * anet_view_1d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0,
            size_t                offset);

    ANET_API struct anet_tensor * anet_view_2d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            size_t                nb1, // row stride in bytes
            size_t                offset);

    ANET_API struct anet_tensor * anet_view_3d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            size_t                nb1, // row   stride in bytes
            size_t                nb2, // slice stride in bytes
            size_t                offset);

    ANET_API struct anet_tensor * anet_view_4d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            size_t                nb1, // row   stride in bytes
            size_t                nb2, // slice stride in bytes
            size_t                nb3,
            size_t                offset);

    ANET_API struct anet_tensor * anet_permute(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   axis0,
            int                   axis1,
            int                   axis2,
            int                   axis3);

    // alias for anet_permute(ctx, a, 1, 0, 2, 3)
    ANET_API struct anet_tensor * anet_transpose(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // supports 4D a:
    // a     [n_embd, ne1, ne2, ne3]
    // b I32 [n_rows, ne2, ne3, 1]
    //
    // return [n_embd, n_rows, ne2, ne3]
    ANET_API struct anet_tensor * anet_get_rows(
            struct anet_context * ctx,
            struct anet_tensor  * a,  // data
            struct anet_tensor  * b); // row indices

    ANET_API struct anet_tensor * anet_get_rows_back(
            struct anet_context * ctx,
            struct anet_tensor  * a,  // gradients of anet_get_rows result
            struct anet_tensor  * b,  // row indices
            struct anet_tensor  * c); // data for anet_get_rows, only used for its shape

    // a TD  [n_embd, ne1,    ne2,    ne3]
    // b TS  [n_embd, n_rows, ne02,   ne03] | ne02 == ne2, ne03 == ne3
    // c I64 [n_rows, ne11,   ne12,   1]    | c[i] in [0, ne1)
    //
    // undefined behavior if destination rows overlap
    //
    // broadcast:
    //   ne2 % ne11 == 0
    //   ne3 % ne12 == 0
    //
    // return view(a)
    ANET_API struct anet_tensor * anet_set_rows(
            struct anet_context * ctx,
            struct anet_tensor  * a,  // destination
            struct anet_tensor  * b,  // source
            struct anet_tensor  * c); // row indices

    ANET_API struct anet_tensor * anet_diag(
        struct anet_context     * ctx,
        struct anet_tensor      * a);

    ANET_API struct anet_tensor * anet_clamp(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float                 min,
            float                 max);

    // in-place, returns view(a)
    ANET_API struct anet_tensor * anet_clamp_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float                 min,
            float                 max);

    ANET_API struct anet_tensor * anet_soft_max(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // in-place, returns view(a)
    ANET_API struct anet_tensor * anet_soft_max_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a);

    // a    [ne0, ne01, ne02, ne03]
    // mask [ne0, ne11, ne12, ne13] | ne11 >= ne01, F16 or F32, optional
    //
    // broadcast:
    //   ne02 % ne12 == 0
    //   ne03 % ne13 == 0
    //
    // fused soft_max(a*scale + mask*(ALiBi slope))
    // max_bias = 0.0f for no ALiBi
    ANET_API struct anet_tensor * anet_soft_max_ext(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * mask,
            float                 scale,
            float                 max_bias);

    ANET_API struct anet_tensor * anet_soft_max_ext_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * mask,
            float                 scale,
            float                 max_bias);

    ANET_API void anet_soft_max_add_sinks(
            struct anet_tensor * a,
            struct anet_tensor * sinks);

    ANET_API struct anet_tensor * anet_soft_max_ext_back(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            float                 scale,
            float                 max_bias);

    // in-place, returns view(a)
    ANET_API struct anet_tensor * anet_soft_max_ext_back_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            float                 scale,
            float                 max_bias);

    // rotary position embedding
    // if (mode & 1) - skip n_past elements (NOT SUPPORTED)
    // if (mode & ANET_ROPE_TYPE_NEOX) - GPT-NeoX style
    //
    // b is an int32 vector with size a->ne[2], it contains the positions
    ANET_API struct anet_tensor * anet_rope(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            int                   n_dims,
            int                   mode);

    // in-place, returns view(a)
    ANET_API struct anet_tensor * anet_rope_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            int                   n_dims,
            int                   mode);

    // RoPE operations with extended options
    // a is the input tensor to apply RoPE to, shape [n_embd, n_head, n_token]
    // b is an int32 vector with size n_token
    // c is freq factors (e.g. phi3-128k), (optional)
    // mode can be ANET_ROPE_TYPE_NORMAL or NEOX; for MROPE and VISION mode, use anet_rope_multi
    //
    // pseudo-code for computing theta:
    //   for i in [0, n_dims/2):
    //     theta[i] = b[i] * powf(freq_base, -2.0 * i / n_dims);
    //     theta[i] = theta[i] / c[i];  # if c is provided, divide theta by c
    //     theta[i] = rope_yarn(theta[i], ...);  # note: theta = theta * freq_scale is applied here
    //
    // other params are used by YaRN RoPE scaling, these default values will disable YaRN:
    //   freq_scale  = 1.0f
    //   ext_factor  = 0.0f
    //   attn_factor = 1.0f
    //   beta_fast   = 0.0f
    //   beta_slow   = 0.0f
    //
    // example:
    //   (marking: c = cos, s = sin, 0 = unrotated)
    //   given a single head with size = 8 --> [00000000]
    //   ANET_ROPE_TYPE_NORMAL  n_dims = 4 --> [cscs0000]
    //   ANET_ROPE_TYPE_NORMAL  n_dims = 8 --> [cscscscs]
    //   ANET_ROPE_TYPE_NEOX    n_dims = 4 --> [ccss0000]
    //   ANET_ROPE_TYPE_NEOX    n_dims = 8 --> [ccccssss]
    ANET_API struct anet_tensor * anet_rope_ext(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            struct anet_tensor  * c,
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // multi-dimensional RoPE, for Qwen-VL and similar vision models
    // mode can be either VISION, MROPE, IMROPE, cannot be combined with NORMAL or NEOX
    // sections specify how many dimensions to rotate in each section:
    //   section length is equivalent to number of cos/sin pairs, NOT the number of dims
    //   (i.e. sum of 4 sections are expected to be n_dims/2)
    //   last sections can be 0, means ignored
    // all other options are identical to anet_rope_ext
    //
    // important note:
    //   - NEOX ordering is automatically applied and cannot be disabled for MROPE and VISION
    //     if you need normal ordering, there are 2 methods:
    //     (1) split the tensor manually using anet_view
    //     (2) permute the weight upon conversion
    //   - for VISION, n_dims must be head_size/2
    //
    // example M-RoPE:
    //  given sections = [t=4, y=2, x=2, 0]
    //  given a single head with size = 18 --> [000000000000000000]
    //  ANET_ROPE_TYPE_MROPE   n_dims = 16 --> [ttttyyxxttttyyxx00] (cos/sin are applied in NEOX ordering)
    //  ANET_ROPE_TYPE_IMROPE  n_dims = 16 --> [ttyxttyxttyxttyx00] (interleaved M-RoPE, still NEOX ordering)
    //  note: the theta for each dim is computed the same way as anet_rope_ext, no matter the section
    //        in other words, idx used for theta: [0123456789... until n_dims/2], not reset for each section
    //
    // example vision RoPE:
    //  given sections = [y=4, x=4, 0, 0] (last 2 sections are ignored)
    //  given a single head with size = 8 --> [00000000]
    //  ANET_ROPE_TYPE_VISION  n_dims = 4 --> [yyyyxxxx]
    //  other values of n_dims are untested and is undefined behavior
    //  note: unlike MROPE, the theta for each dim is computed differently for each section
    //        in other words, idx used for theta: [0123] for y section, then [0123] for x section
    ANET_API struct anet_tensor * anet_rope_multi(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            struct anet_tensor  * c,
            int                   n_dims,
            int                   sections[ANET_MROPE_SECTIONS],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // in-place, returns view(a)
    ANET_API struct anet_tensor * anet_rope_ext_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            struct anet_tensor  * c,
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    ANET_API struct anet_tensor * anet_rope_multi_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            struct anet_tensor  * c,
            int                   n_dims,
            int                   sections[ANET_MROPE_SECTIONS],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // rotary position embedding backward, i.e compute dx from dy
    // a - dy
    ANET_API struct anet_tensor * anet_rope_ext_back(
            struct anet_context * ctx,
            struct anet_tensor  * a, // gradients of anet_rope result
            struct anet_tensor  * b, // positions
            struct anet_tensor  * c, // freq factors
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    ANET_API struct anet_tensor * anet_rope_multi_back(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            struct anet_tensor  * c,
            int                   n_dims,
            int                   sections[4],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // set the offset dims for RoPE
    // a must be ANET_OP_ROPE or ANET_OP_ROPE_BACK
    // vision RoPE is not supported
    // example: (marking: x = rotated, 0 = unrotated)
    //     n_embd = 10, n_dims = 4, offset = 2 --> [00xxxx0000]
    ANET_API struct anet_tensor * anet_rope_set_offset(
            struct anet_tensor  * a,
            int                   n_offs);

    // control rounding of YaRN correction bounds (default: true)
    ANET_API struct anet_tensor * anet_rope_set_truncate(
            struct anet_tensor * a,
            bool                 truncate);

    // im2col
    // converts data into a format that effectively results in a convolution when combined with matrix multiplication
    ANET_API struct anet_tensor * anet_im2col(
            struct anet_context * ctx,
            struct anet_tensor  * a,  // convolution kernel
            struct anet_tensor  * b,  // data
            int                   s0, // stride dimension 0
            int                   s1, // stride dimension 1
            int                   p0, // padding dimension 0
            int                   p1, // padding dimension 1
            int                   d0, // dilation dimension 0
            int                   d1, // dilation dimension 1
            bool                  is_2D,
            enum anet_type        dst_type);

    ANET_API struct anet_tensor * anet_im2col_back(
        struct anet_context * ctx,
        struct anet_tensor  * a,  // convolution kernel
        struct anet_tensor  * b,  // gradient of im2col output
        int64_t             * ne, // shape of im2col input
        int                   s0, // stride dimension 0
        int                   s1, // stride dimension 1
        int                   p0, // padding dimension 0
        int                   p1, // padding dimension 1
        int                   d0, // dilation dimension 0
        int                   d1, // dilation dimension 1
        bool                  is_2D);

    // col2im_1d: scatter-add GEMM columns back to 1D signal
    // a: [K*OC, T_in]  (columns from matmul, K = a->ne[0]/OC)
    // result: [T_out, OC]  where T_out = (T_in - 1)*s0 + K - 2*p0
    ANET_API struct anet_tensor * anet_col2im_1d(
        struct anet_context * ctx,
        struct anet_tensor  * a,   // columns [K*OC, T_in]
        int                   s0,  // stride
        int                   oc,  // output channels
        int                   p0); // padding to crop from both sides

    ANET_API struct anet_tensor * anet_conv_1d(
            struct anet_context * ctx,
            struct anet_tensor  * a,   // convolution kernel
            struct anet_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    // conv_1d with padding = half
    // alias for anet_conv_1d(a, b, s, a->ne[0]/2, d)
    ANET_API struct anet_tensor* anet_conv_1d_ph(
            struct anet_context * ctx,
            struct anet_tensor  * a,  // convolution kernel
            struct anet_tensor  * b,  // data
            int                   s,  // stride
            int                   d); // dilation

    // depthwise
    // TODO: this is very likely wrong for some cases! - needs more testing
    ANET_API struct anet_tensor * anet_conv_1d_dw(
            struct anet_context * ctx,
            struct anet_tensor  * a,   // convolution kernel
            struct anet_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    ANET_API struct anet_tensor * anet_conv_1d_dw_ph(
            struct anet_context * ctx,
            struct anet_tensor  * a,   // convolution kernel
            struct anet_tensor  * b,   // data
            int                   s0,  // stride
            int                   d0); // dilation

    ANET_API struct anet_tensor * anet_conv_transpose_1d(
            struct anet_context * ctx,
            struct anet_tensor  * a,   // convolution kernel
            struct anet_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    ANET_API struct anet_tensor * anet_conv_2d(
            struct anet_context * ctx,
            struct anet_tensor  * a,   // convolution kernel
            struct anet_tensor  * b,   // data
            int                   s0,  // stride dimension 0
            int                   s1,  // stride dimension 1
            int                   p0,  // padding dimension 0
            int                   p1,  // padding dimension 1
            int                   d0,  // dilation dimension 0
            int                   d1); // dilation dimension 1

    ANET_API struct anet_tensor * anet_im2col_3d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            int64_t               IC,
            int                   s0, // stride width
            int                   s1, // stride height
            int                   s2, // stride depth
            int                   p0, // padding width
            int                   p1, // padding height
            int                   p2, // padding depth
            int                   d0, // dilation width
            int                   d1, // dilation height
            int                   d2, // dilation depth
            enum anet_type        dst_type);

    // a: [OC*IC, KD, KH, KW]
    // b: [N*IC, ID, IH, IW]
    // result: [N*OC, OD, OH, OW]
    ANET_API struct anet_tensor * anet_conv_3d(
                struct anet_context * ctx,
                struct anet_tensor  * a,
                struct anet_tensor  * b,
                int64_t               IC,
                int                   s0, // stride width
                int                   s1, // stride height
                int                   s2, // stride depth
                int                   p0, // padding width
                int                   p1, // padding height
                int                   p2, // padding depth
                int                   d0, // dilation width
                int                   d1, // dilation height
                int                   d2  // dilation depth
        );

    // kernel size is a->ne[0] x a->ne[1]
    // stride is equal to kernel size
    // padding is zero
    // example:
    // a:     16   16    3  768
    // b:   1024 1024    3    1
    // res:   64   64  768    1
    // used in sam
    ANET_API struct anet_tensor * anet_conv_2d_sk_p0(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    // kernel size is a->ne[0] x a->ne[1]
    // stride is 1
    // padding is half
    // example:
    // a:      3    3    256  256
    // b:     64   64    256    1
    // res:   64   64    256    1
    // used in sam
    ANET_API struct anet_tensor * anet_conv_2d_s1_ph(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b);

    // depthwise (via im2col and mul_mat)
    ANET_API struct anet_tensor * anet_conv_2d_dw(
            struct anet_context * ctx,
            struct anet_tensor  * a,  // convolution kernel
            struct anet_tensor  * b,  // data
            int                  s0,  // stride dimension 0
            int                  s1,  // stride dimension 1
            int                  p0,  // padding dimension 0
            int                  p1,  // padding dimension 1
            int                  d0,  // dilation dimension 0
            int                  d1); // dilation dimension 1

    // Depthwise 2D convolution
    // may be faster than anet_conv_2d_dw, but not available in all backends
    // a:   KW    KH    1    C    convolution kernel
    // b:   W     H     C    N    input data
    // res: W_out H_out C    N
    ANET_API struct anet_tensor * anet_conv_2d_dw_direct(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            int                   stride0,
            int                   stride1,
            int                   pad0,
            int                   pad1,
            int                   dilation0,
            int                   dilation1);

    ANET_API struct anet_tensor * anet_conv_transpose_2d_p0(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            int                   stride);

    ANET_API struct anet_tensor * anet_conv_2d_direct(
            struct anet_context * ctx,
            struct anet_tensor  * a,   // convolution kernel [KW, KH, IC, OC]
            struct anet_tensor  * b,   // input data [W, H, C, N]
            int                   s0,  // stride dimension 0
            int                   s1,  // stride dimension 1
            int                   p0,  // padding dimension 0
            int                   p1,  // padding dimension 1
            int                   d0,  // dilation dimension 0
            int                   d1); // dilation dimension 1

    ANET_API struct anet_tensor * anet_conv_3d_direct(
            struct anet_context * ctx,
            struct anet_tensor  * a,   // kernel [KW, KH, KD, IC * OC]
            struct anet_tensor  * b,   // input  [W, H, D, C * N]
            int                   s0,  // stride
            int                   s1,
            int                   s2,
            int                   p0,  // padding
            int                   p1,
            int                   p2,
            int                   d0,  // dilation
            int                   d1,
            int                   d2,
            int                   n_channels,
            int                   n_batch,
            int                   n_channels_out);

    enum anet_op_pool {
        ANET_OP_POOL_MAX,
        ANET_OP_POOL_AVG,
        ANET_OP_POOL_COUNT,
    };

    ANET_API struct anet_tensor * anet_pool_1d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            enum anet_op_pool     op,
            int                   k0, // kernel size
            int                   s0, // stride
            int                   p0); // padding

    // the result will have 2*p0 padding for the first dimension
    // and 2*p1 padding for the second dimension
    ANET_API struct anet_tensor * anet_pool_2d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            enum anet_op_pool     op,
            int                   k0,
            int                   k1,
            int                   s0,
            int                   s1,
            float                 p0,
            float                 p1);

    ANET_API struct anet_tensor * anet_pool_2d_back(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * af, // "a"/input used in forward pass
            enum anet_op_pool     op,
            int                   k0,
            int                   k1,
            int                   s0,
            int                   s1,
            float                 p0,
            float                 p1);

    enum anet_scale_mode {
        ANET_SCALE_MODE_NEAREST  = 0,
        ANET_SCALE_MODE_BILINEAR = 1,
        ANET_SCALE_MODE_BICUBIC  = 2,

        ANET_SCALE_MODE_COUNT = 3
    };

    enum anet_scale_flag {
        ANET_SCALE_FLAG_ALIGN_CORNERS = (1 << 8),
        ANET_SCALE_FLAG_ANTIALIAS     = (1 << 9),
    };

    // interpolate
    // multiplies ne0 and ne1 by scale factor
    ANET_API struct anet_tensor * anet_upscale(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   scale_factor,
            enum anet_scale_mode  mode);

    // Up- or downsamples the input to the specified size.
    // 2D scale modes (eg. bilinear) are applied to the first two dimensions.
    ANET_API struct anet_tensor * anet_interpolate(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            uint32_t              mode); // anet_scale_mode [ | anet_scale_flag...]

    // pad each dimension with zeros: [x, ..., x] -> [x, ..., x, 0, ..., 0]
    ANET_API struct anet_tensor * anet_pad(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                  p0,
            int                  p1,
            int                  p2,
            int                  p3);

    // pad each dimension with values on the other side of the torus (looping around)
    ANET_API struct anet_tensor * anet_pad_circular(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   p0,
            int                   p1,
            int                   p2,
            int                   p3);

    ANET_API struct anet_tensor * anet_pad_ext(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                  lp0,
            int                  rp0,
            int                  lp1,
            int                  rp1,
            int                  lp2,
            int                  rp2,
            int                  lp3,
            int                  rp3
            );

    // pad each dimension with values on the other side of the torus (looping around)
    ANET_API struct anet_tensor * anet_pad_ext_circular(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   lp0,
            int                   rp0,
            int                   lp1,
            int                   rp1,
            int                   lp2,
            int                   rp2,
            int                   lp3,
            int                   rp3);

    // pad each dimension with reflection: [a, b, c, d] -> [b, a, b, c, d, c]
    ANET_API struct anet_tensor * anet_pad_reflect_1d(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   p0,
            int                   p1);

    // Move tensor elements by an offset given for each dimension. Elements that
    // are shifted beyond the last position are wrapped around to the beginning.
    ANET_API struct anet_tensor * anet_roll(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   shift0,
            int                   shift1,
            int                   shift2,
            int                   shift3);

    // Convert matrix into a triangular one (upper, strict upper, lower or strict lower) by writing
    // zeroes everywhere outside the masked area
    ANET_API struct anet_tensor * anet_tri(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            enum anet_tri_type    type);

    // Fill tensor a with constant c
    ANET_API struct anet_tensor * anet_fill(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float                 c);

    ANET_API struct anet_tensor * anet_fill_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            float                 c);

    // timesteps: [N,]
    // return: [N, dim]
    ANET_API struct anet_tensor * anet_timestep_embedding(
            struct anet_context * ctx,
            struct anet_tensor  * timesteps,
            int                   dim,
            int                   max_period);

    // sort rows
    enum anet_sort_order {
        ANET_SORT_ORDER_ASC,
        ANET_SORT_ORDER_DESC,
    };

    ANET_API struct anet_tensor * anet_argsort(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            enum anet_sort_order  order);

    // similar to anet_top_k but implemented as `argsort` + `view`
    ANET_API struct anet_tensor * anet_argsort_top_k(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   k);

    // top k elements per row
    // note: the resulting top k indices are in no particular order
    ANET_API struct anet_tensor * anet_top_k(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   k);

    ANET_API struct anet_tensor * anet_arange(
            struct anet_context * ctx,
            float                 start,
            float                 stop,
            float                 step);

    // q:    [n_embd_k, n_batch, n_head,    ne3 ]
    // k:    [n_embd_k, n_kv,    n_head_kv, ne3 ]
    // v:    [n_embd_v, n_kv,    n_head_kv, ne3 ] !! not transposed !!
    // mask: [n_kv,     n_batch, ne32,      ne33]
    // res:  [n_embd_v, n_head,  n_batch,   ne3 ] !! permuted !!
    //
    // broadcast:
    //   n_head % n_head_kv == 0
    //   n_head % ne32      == 0
    //   ne3    % ne33      == 0
    //
    ANET_API struct anet_tensor * anet_flash_attn_ext(
            struct anet_context * ctx,
            struct anet_tensor  * q,
            struct anet_tensor  * k,
            struct anet_tensor  * v,
            struct anet_tensor  * mask,
            float                 scale,
            float                 max_bias,
            float                 logit_softcap);

    // same as anet_flash_attn_ext, but each q slice attends to its own list of K/V rows
    // q:       [n_embd_k, n_batch, n_head,    ne3]
    // k:       [n_embd_k, n_rows,  n_head_kv, 1  ] shared by all q slices
    // v:       [n_embd_v, n_rows,  n_head_kv, 1  ]
    // mask:    [n_kv,     n_batch, ne32,      ne3]
    // kv_rows: [n_kv,     ne3] I32, mask column i of slice i3 uses row kv_rows[i, i3] of k and v
    // negative rows are padding, their mask entries must be -inf
    ANET_API struct anet_tensor * anet_flash_attn_ext_rows(
            struct anet_context * ctx,
            struct anet_tensor  * q,
            struct anet_tensor  * k,
            struct anet_tensor  * v,
            struct anet_tensor  * mask,
            struct anet_tensor  * kv_rows,
            float                 scale,
            float                 max_bias,
            float                 logit_softcap);

    ANET_API enum anet_prec anet_flash_attn_ext_get_prec(
            const struct anet_tensor * a);

    // Use finite mask entries as a sparse K/V set. Set 0 to disable.
    // n_kv_max must bound the number of finite entries in every mask row.
    ANET_API void anet_flash_attn_ext_set_n_kv_max(
            struct anet_tensor * a,
            int32_t              n_kv_max);

    ANET_API void anet_flash_attn_ext_set_sinks(
            struct anet_tensor * a,
            struct anet_tensor * sinks);

    ANET_DEPRECATED(ANET_API void anet_flash_attn_ext_add_sinks(
            struct anet_tensor * a,
            struct anet_tensor * sinks),
            "use anet_flash_attn_ext_set_sinks instead");

    // Add bias[bias_idxs[key, query], head, query] to the mask, in F32.
    // The bias is added after the KQ scaling.
    // Queries from all streams are flattened in stream order. Indices must be in [0, bias->ne[0]).
    // If bias_idxs is NULL, bias is a dense K*Q bias with shape [n_kv, n_batch, n_head_kv, n_stream].
    ANET_API void anet_flash_attn_ext_set_bias(
            struct anet_tensor * a,
            struct anet_tensor * bias,
            struct anet_tensor * bias_idxs);

    ANET_DEPRECATED(ANET_API bool anet_flash_attn_ext_has_indexed_bias(const struct anet_tensor * a),
            "use anet_flash_attn_ext_bias_is_indexed instead");

    ANET_DEPRECATED(ANET_API void anet_flash_attn_ext_add_indexed_bias(
            struct anet_tensor * a,
            struct anet_tensor * bias,
            struct anet_tensor * bias_idxs),
            "use anet_flash_attn_ext_set_bias instead");

    // TODO: needs to be adapted to anet_flash_attn_ext
    ANET_API struct anet_tensor * anet_flash_attn_back(
            struct anet_context * ctx,
            struct anet_tensor  * q,
            struct anet_tensor  * k,
            struct anet_tensor  * v,
            struct anet_tensor  * d,
            bool                  masked);

    // sx is F32, F16 or BF16, the result has the type of sx
    ANET_API struct anet_tensor * anet_ssm_conv(
            struct anet_context * ctx,
            struct anet_tensor  * sx,
            struct anet_tensor  * c);

    ANET_API struct anet_tensor * anet_ssm_scan(
            struct anet_context * ctx,
            struct anet_tensor  * s,
            struct anet_tensor  * x,
            struct anet_tensor  * dt,
            struct anet_tensor  * A,
            struct anet_tensor  * B,
            struct anet_tensor  * C,
            struct anet_tensor  * ids,
            int64_t               K);

    // partition into non-overlapping windows with padding if needed
    // example:
    // a:   768   64   64    1
    // w:    14
    // res: 768   14   14    25
    // used in sam
    ANET_API struct anet_tensor * anet_win_part(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   w);

    // reverse of anet_win_part
    // used in sam
    ANET_API struct anet_tensor * anet_win_unpart(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   w0,
            int                   h0,
            int                   w);

    ANET_API struct anet_tensor * anet_unary(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            enum anet_unary_op    op);

    ANET_API struct anet_tensor * anet_unary_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            enum anet_unary_op    op);

    // used in sam
    ANET_API struct anet_tensor * anet_get_rel_pos(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            int                   qh,
            int                   kh);

    // used in sam
    ANET_API struct anet_tensor * anet_add_rel_pos(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * pw,
            struct anet_tensor  * ph);

    ANET_API struct anet_tensor * anet_add_rel_pos_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * pw,
            struct anet_tensor  * ph);

    ANET_API struct anet_tensor * anet_rwkv_wkv6(
            struct anet_context * ctx,
            struct anet_tensor  * k,
            struct anet_tensor  * v,
            struct anet_tensor  * r,
            struct anet_tensor  * tf,
            struct anet_tensor  * td,
            struct anet_tensor  * state);

    ANET_API struct anet_tensor * anet_gated_linear_attn(
            struct anet_context * ctx,
            struct anet_tensor  * k,
            struct anet_tensor  * v,
            struct anet_tensor  * q,
            struct anet_tensor  * g,
            struct anet_tensor  * state,
            float scale);

    ANET_API struct anet_tensor * anet_rwkv_wkv7(
            struct anet_context * ctx,
            struct anet_tensor  * r,
            struct anet_tensor  * w,
            struct anet_tensor  * k,
            struct anet_tensor  * v,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            struct anet_tensor  * state);

    /* Solves a specific equation of the form Ax=B, where A is a triangular matrix
    *  without zeroes on the diagonal (i.e. invertible).
    *  B can have any number of columns, but must have the same number of rows as A
    *  If A is [n, n] and B is [n, m], then the result will be [n, m] as well
    *  Has O(n^3) complexity (unlike most matrix ops out there), so use on cases
    *  where n > 100 sparingly, pre-chunk if necessary.
    *
    *  If left = false, solves xA=B instead
    *  If lower = false, assumes upper triangular instead
    *  If uni = true, assumes diagonal of A to be all ones (will override actual values)
    *
    *  TODO: currently only lower, right, non-unitriangular variant is implemented
    */
    ANET_API struct anet_tensor * anet_solve_tri(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            bool                  left,
            bool                  lower,
            bool                  uni);

    // TODO: add anet_gated_delta_net_set_bcast() to be able to configure Q, K broadcast type: tiled vs interleaved [TAG_ANET_GDN_BCAST]
    //
    // tensor shapes (S_k == S_v, H_v % H_k == 0):
    //   q, k  : [S_k, H_k, n_tokens, n_seqs]
    //   v     : [S_v, H_v, n_tokens, n_seqs]
    //   g     : [1, H_v, n_tokens, n_seqs] (scalar gate) or [S_v, H_v, n_tokens, n_seqs] (KDA)
    //   beta  : [1, H_v, n_tokens, n_seqs]
    //   state : [S_v, S_v, H_v, n_seqs] -- initial recurrent state s0
    //
    // q, k and v are F32 or BF16 (one type for the three), the other inputs and the output are F32
    //
    // the output packs the attention scores [S_v, H_v, n_tokens, n_seqs] followed by the final state [S_v, S_v, H_v, n_seqs]
    //
    // replay (optional, set all of pend_k, pend_v, pend_gb and n_rep, or none): first runs the pending tokens of the
    // previous ubatch, so that a rollback only drops pending tokens instead of restoring a snapshot
    //   pend_k  : [S_k, H_k, n_pend, n_seqs]
    //   pend_v  : [S_v, H_v, n_pend, n_seqs]
    //   pend_gb : [g0, H_v, 2*n_pend, n_seqs], the gates of the n_pend tokens, then their betas (in element 0)
    //   n_rep   : I32 [n_seqs], number of pending tokens to replay (<= n_pend)
    // the state output is the state after the replay if keep is true, else the final state.
    // op param 1 is n_pend (0 without replay): backends that do not implement the replay reject the op when it is set
    ANET_API struct anet_tensor * anet_gated_delta_net_ext(
            struct anet_context * ctx,
            struct anet_tensor  * q,
            struct anet_tensor  * k,
            struct anet_tensor  * v,
            struct anet_tensor  * g,
            struct anet_tensor  * beta,
            struct anet_tensor  * state,
            struct anet_tensor  * pend_k,
            struct anet_tensor  * pend_v,
            struct anet_tensor  * pend_gb,
            struct anet_tensor  * n_rep,
            bool                  keep);

    // the output packs the attention scores followed by K state snapshots, most-recent first (slot 0 = final state,
    // slot s = state s tokens back). when n_tokens < K only slots 0..n_tokens-1 are written. when n_tokens > K only
    // slot 0 is guaranteed; backends may leave slots 1..K-1 unwritten.
    ANET_DEPRECATED(ANET_API struct anet_tensor * anet_gated_delta_net(
            struct anet_context * ctx,
            struct anet_tensor  * q,
            struct anet_tensor  * k,
            struct anet_tensor  * v,
            struct anet_tensor  * g,
            struct anet_tensor  * beta,
            struct anet_tensor  * state,
            int64_t               K),
        "use anet_gated_delta_net_ext instead");

    // DSA lightning indexer
    //
    // q:       [n_embd_idx, n_head_idx, n_batch, ne3 ]
    // k:       [n_embd_idx, 1,          n_kv,    ne3 ]
    // weights: [n_head_idx, n_batch,    1,       ne3 ] !! prescaled !!
    // mask:    [n_kv,       n_batch,    1,       ne33] !! f16 !!
    // res:     [n_kv,       n_batch,    1,       ne3 ]
    //
    // broadcast:
    //   ne3 % ne33 == 0
    //
    ANET_API struct anet_tensor * anet_lightning_indexer(
            struct anet_context * ctx,
            struct anet_tensor  * q,
            struct anet_tensor  * k,
            struct anet_tensor  * weights,
            struct anet_tensor  * mask);

    // DeepSeek V4 hyper-connections (ref. https://arxiv.org/pdf/2512.24880)
    // In short these operations are replacements for the original residual connection (x = transformer(x) + x)
    // using a richer representation through streams.
    //
    // hc_comb: mixes [(2 + hc)*hc, n_tokens], scale [3], base [(2 + hc)*hc]
    //          -> [dst_hc, src_hc, n_tokens]
    // logits[dst, src, t] = mixes[2*hc + dst + hc*src, t]*scale[2]
    //                         + base[2*hc + dst + hc*src]
    // Softmax over dst, add eps, normalize over src, then repeat normalization
    // over dst followed by src for iterations 1 through n_iter - 1.
    ANET_API struct anet_tensor * anet_dsv4_hc_comb(
            struct anet_context * ctx,
            struct anet_tensor  * mixes,
            struct anet_tensor  * scale,
            struct anet_tensor  * base,
            float                 eps,
            int32_t               n_iter);

    // hc_pre: x [n_embd, hc, n_tokens], weights [hc, n_tokens] -> [n_embd, n_tokens]
    //   result[i, t] = sum_h x[i, h, t]*weights[h, t]
    //
    ANET_API struct anet_tensor * anet_dsv4_hc_pre(
            struct anet_context * ctx,
            struct anet_tensor  * x,
            struct anet_tensor  * weights);

    // hc_pre with a per-element gate (Qwen3.8-Flash-Next): gate [n_embd, hc, n_tokens]
    //   result[i, t] = scale*sum_h x[i, h, t]*sigmoid(gate[i, h, t])
    //
    ANET_API struct anet_tensor * anet_dsv4_hc_pre_gated(
            struct anet_context * ctx,
            struct anet_tensor  * x,
            struct anet_tensor  * gate,
            float                 scale);

    // hc_post: x [n_embd, n_tokens], residual [n_embd, hc, n_tokens],
    //          post [hc, n_tokens], comb [dst_hc, src_hc, n_tokens]
    //          -> [n_embd, hc, n_tokens]
    //   result[i, dst, t] = x[i, t]*post[dst, t]
    //                       + sum_src residual[i, src, t]*comb[dst, src, t]
    //   comb == NULL uses the identity: result[i, dst, t] = x[i, t]*post[dst, t] + residual[i, dst, t]
    //
    ANET_API struct anet_tensor * anet_dsv4_hc_post(
            struct anet_context * ctx,
            struct anet_tensor  * x,
            struct anet_tensor  * residual,
            struct anet_tensor  * post,
            struct anet_tensor  * comb);

    // top-k sparse attention mask: keep the mask cells of the live picks and the extra cells, set the rest to -inf
    //
    // mask:   [n_kv,    m1,  m2,  m3]  f16 or f32, broadcast to the rows of top_k
    // top_k:  [n_top,   ne1, ne2, ne3] i32, picks of each row
    // score:  [n_pick,  ne1, ne2, ne3] f32, can be NULL: a pick is live when its score is above -inf, else every pick is live
    // blocks: [n_blk,   n_pick]        i32, can be NULL: the member cells of each pick, else a pick is a cell
    // extra:  [n_extra, ne1, ne2, ne3] i32, can be NULL: cells of each row kept without a pick
    // res:    [n_kv,    ne1, ne2, ne3] same type as mask
    //
    // res[c, i] = mask[c, i % m] when c is a cell of a live pick of row i or an extra cell of row i, else -inf
    // picks and cells out of range are skipped
    //
    ANET_API struct anet_tensor * anet_top_k_mask(
            struct anet_context * ctx,
            struct anet_tensor  * mask,
            struct anet_tensor  * top_k,
            struct anet_tensor  * score,
            struct anet_tensor  * blocks,
            struct anet_tensor  * extra);

    // custom operators

    typedef void (*anet_custom1_op_t)(struct anet_tensor * dst , const struct anet_tensor * a, int ith, int nth, void * userdata);
    typedef void (*anet_custom2_op_t)(struct anet_tensor * dst , const struct anet_tensor * a, const struct anet_tensor * b, int ith, int nth, void * userdata);
    typedef void (*anet_custom3_op_t)(struct anet_tensor * dst , const struct anet_tensor * a, const struct anet_tensor * b, const struct anet_tensor * c, int ith, int nth, void * userdata);

#define ANET_N_TASKS_MAX (-1)
    // n_tasks == ANET_N_TASKS_MAX means to use max number of tasks

    ANET_API struct anet_tensor * anet_map_custom1(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            anet_custom1_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    ANET_API struct anet_tensor * anet_map_custom1_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            anet_custom1_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    ANET_API struct anet_tensor * anet_map_custom2(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            anet_custom2_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    ANET_API struct anet_tensor * anet_map_custom2_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            anet_custom2_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    ANET_API struct anet_tensor * anet_map_custom3(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            struct anet_tensor  * c,
            anet_custom3_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    ANET_API struct anet_tensor * anet_map_custom3_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * b,
            struct anet_tensor  * c,
            anet_custom3_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    typedef void (*anet_custom_op_t)(struct anet_tensor * dst, int ith, int nth, void * userdata);

    // Internal ops
    //
    // With fun == NULL the node is an internal op: userdata must point to a null-terminated string that identifies
    // an op implemented in the backends (e.g. "anet_internal_saxpy"). The string must outlive the graph.
    //
    // Internal ops work like the regular ops: the CPU backend implements all of them, the other backends report
    // the ones they implement in supports_op. They are not part of the API and can change or be removed at any time.

#define ANET_INTERNAL_OP_PARAMS 8
    // the params of an internal op are stored in the op_params of the node, starting at this index

    ANET_API struct anet_tensor * anet_custom_4d(
            struct anet_context * ctx,
            enum anet_type        type,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            struct anet_tensor ** args,
            int                   n_args,
            anet_custom_op_t      fun,
            int                   n_tasks,
            void                * userdata);

    ANET_API struct anet_tensor * anet_custom_inplace(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor ** args,
            int                   n_args,
            anet_custom_op_t      fun,
            int                   n_tasks,
            void                * userdata);

    // Busy-wait operator for scheduling and backend testing.
    ANET_API struct anet_tensor * anet_sleep(
            struct anet_context * ctx,
            struct anet_tensor  * a,   // wait after this tensor has executed, return value is simply a full view of this tensor
            int32_t               us); // amount of time to wait in microseconds

    // loss function

    ANET_API struct anet_tensor * anet_cross_entropy_loss(
            struct anet_context * ctx,
            struct anet_tensor  * a,  // logits
            struct anet_tensor  * b); // labels

    ANET_API struct anet_tensor * anet_cross_entropy_loss_back(
            struct anet_context * ctx,
            struct anet_tensor  * a,  // logits
            struct anet_tensor  * b,  // labels
            struct anet_tensor  * c); // gradients of cross_entropy_loss result

    // AdamW optimizer step
    // Paper: https://arxiv.org/pdf/1711.05101v3.pdf
    // PyTorch: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
    ANET_API struct anet_tensor * anet_opt_step_adamw(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * grad,
            struct anet_tensor  * m,
            struct anet_tensor  * v,
            struct anet_tensor  * adamw_params); // parameters such as the learning rate

    // stochastic gradient descent step (with weight decay)
    ANET_API struct anet_tensor * anet_opt_step_sgd(
            struct anet_context * ctx,
            struct anet_tensor  * a,
            struct anet_tensor  * grad,
            struct anet_tensor  * sgd_params); // alpha, weight decay

    // build forward multiple tensors and select one of them for computing
    // this is useful for creating graphs that have constant topology but compute different things based on the input
    //
    // nodes:
    //   | - build forward into the graph but do not compute
    //   c - build forward into the graph and compute
    //
    //    |  |  ...  c  ...  |
    //    |  |  ...  c  ...  |
    //    |  |  ...  c  ...  |
    //   [0  1  ... idx ...  n-1]        <-- anet_build_forward_select(..., n, idx)
    //               c
    //               c
    //
    // example:
    //   struct anet_tensor * curs[3];
    //
    //   curs[0]  = compute0(...);
    //   curs[1]  = compute1(...);
    //   curs[2]  = compute2(...);
    //
    //   int idx = select_branch(some_input);
    //
    //   struct anet_tensor * out = anet_build_forward_select(cgraph, curs, 3, idx);
    //
    ANET_API struct anet_tensor * anet_build_forward_select(
            struct anet_cgraph  * cgraph,
            struct anet_tensor ** tensors,
            int                   n_tensors,
            int                   idx);

    ANET_API void anet_build_forward_expand(
            struct anet_cgraph  * cgraph,
            struct anet_tensor  * tensor);

    // add the tensor and its parents to the graph without marking them for compute
    // the flag is set later, when the tensor is reached from a node that computes
    ANET_API void anet_build_forward_order(
            struct anet_cgraph  * cgraph,
            struct anet_tensor  * tensor);

    ANET_API void anet_build_backward_expand(
            struct anet_context *  ctx,        // context for gradient computation
            struct anet_cgraph  *  cgraph,
            struct anet_tensor  ** grad_accs);

    // graph allocation in a context
    ANET_API struct anet_cgraph * anet_new_graph       (struct anet_context * ctx); // size = ANET_DEFAULT_GRAPH_SIZE, grads = false
    ANET_API struct anet_cgraph * anet_new_graph_custom(struct anet_context * ctx, size_t size, bool grads);
    ANET_API struct anet_cgraph * anet_graph_dup       (struct anet_context * ctx, struct anet_cgraph * cgraph, bool force_grads);
    ANET_API void                 anet_graph_cpy       (struct anet_cgraph * src, struct anet_cgraph * dst);
    ANET_API void                 anet_graph_reset     (struct anet_cgraph * cgraph); // set regular grads + optimizer momenta to 0, set loss grad to 1
    ANET_API void                 anet_graph_clear     (struct anet_cgraph * cgraph);

    ANET_API int                   anet_graph_size   (struct anet_cgraph * cgraph);
    ANET_API struct anet_tensor *  anet_graph_node   (struct anet_cgraph * cgraph, int i); // if i < 0, returns nodes[n_nodes + i]
    ANET_API struct anet_tensor ** anet_graph_nodes  (struct anet_cgraph * cgraph);
    ANET_API int                   anet_graph_n_nodes(struct anet_cgraph * cgraph);

    ANET_API void   anet_graph_add_node(struct anet_cgraph * cgraph, struct anet_tensor * tensor);

    ANET_API size_t anet_graph_overhead(void);
    ANET_API size_t anet_graph_overhead_custom(size_t size, bool grads);

    ANET_API struct anet_tensor * anet_graph_get_tensor  (const struct anet_cgraph * cgraph, const char * name);
    ANET_API struct anet_tensor * anet_graph_get_grad    (const struct anet_cgraph * cgraph, const struct anet_tensor * node);
    ANET_API struct anet_tensor * anet_graph_get_grad_acc(const struct anet_cgraph * cgraph, const struct anet_tensor * node);

    // print info and performance information for the graph
    ANET_API void anet_graph_print(const struct anet_cgraph * cgraph);

    // dump the graph into a file using the dot format
    ANET_API void anet_graph_dump_dot(const struct anet_cgraph * gb, const struct anet_cgraph * cgraph, const char * filename);

    // TODO these functions were sandwiched in the old optimization interface, is there a better place for them?
    typedef void (*anet_log_callback)(enum anet_log_level level, const char * text, void * user_data);

    // Set callback for all future logging events.
    // If this is not called, or NULL is supplied, everything is output on stderr.
    ANET_API void anet_log_get(anet_log_callback * log_callback, void ** user_data);
    ANET_API void anet_log_set(anet_log_callback   log_callback, void *  user_data);

    ANET_API struct anet_tensor * anet_set_zero(struct anet_tensor * tensor);

    //
    // quantization
    //

    // - anet_quantize_init can be called multiple times with the same type
    //   it will only initialize the quantization tables for the first call or after anet_quantize_free
    //   automatically called by anet_quantize_chunk for convenience
    //
    // - anet_quantize_free will free any memory allocated by anet_quantize_init
    //   call this at the end of the program to avoid memory leaks
    //
    // note: these are thread-safe
    //
    ANET_API void anet_quantize_init(enum anet_type type);
    ANET_API void anet_quantize_free(void);

    // some quantization type cannot be used without an importance matrix
    ANET_API bool anet_quantize_requires_imatrix(enum anet_type type);

    // calls anet_quantize_init internally (i.e. can allocate memory)
    ANET_API size_t anet_quantize_chunk(
            enum anet_type   type,
               const float * src,
                      void * dst,
                   int64_t   start,
                   int64_t   nrows,
                   int64_t   n_per_row,
               const float * imatrix);

#ifdef __cplusplus
    // restrict not standard in C++
#    if defined(__GNUC__)
#        define ANET_RESTRICT __restrict__
#    elif defined(__clang__)
#        define ANET_RESTRICT __restrict
#    elif defined(_MSC_VER)
#        define ANET_RESTRICT __restrict
#    else
#        define ANET_RESTRICT
#    endif
#else
#    if defined (_MSC_VER) && (__STDC_VERSION__ < 201112L)
#        define ANET_RESTRICT __restrict
#    else
#        define ANET_RESTRICT restrict
#    endif
#endif
    typedef void (*anet_to_float_t)  (const void  * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
    typedef void (*anet_from_float_t)(const float * ANET_RESTRICT x, void  * ANET_RESTRICT y, int64_t k);

    // TODO: deprecate struct definition from the public API, replace with functions [TAG_ANET_AVOID_PUBLIC_STRUCTS]
    struct anet_type_traits {
        const char             * type_name;
        int64_t                  blck_size;
        int64_t                  blck_size_interleave; // interleave elements in blocks
        size_t                   type_size;
        bool                     is_quantized; // whether it's a block-quantized data-type
        //bool                     needs_scale; // add this flag in the next update [TAG_ANET_VERSION_MAJOR_UPDATE]
        anet_to_float_t          to_float;
        anet_from_float_t        from_float_ref;
    };

    ANET_API const struct anet_type_traits * anet_get_type_traits(enum anet_type type);

    // anet threadpool
    // TODO: currently, only a few functions are in the base anet API, while the rest are in the CPU backend
    // the goal should be to create an API that other backends can use move everything to the anet base

    // scheduling priorities
    enum anet_sched_priority {
        ANET_SCHED_PRIO_LOW = -1,
        ANET_SCHED_PRIO_NORMAL,
        ANET_SCHED_PRIO_MEDIUM,
        ANET_SCHED_PRIO_HIGH,
        ANET_SCHED_PRIO_REALTIME
    };

    // threadpool params
    // Use anet_threadpool_params_default() or anet_threadpool_params_init() to populate the defaults
    // TODO: deprecate struct definition from the public API, replace with functions [TAG_ANET_AVOID_PUBLIC_STRUCTS]
    struct anet_threadpool_params {
        bool                cpumask[ANET_MAX_N_THREADS]; // mask of cpu cores (all-zeros means use default affinity settings)
        int                 n_threads;                   // number of threads
        enum anet_sched_priority prio;                   // thread priority
        uint32_t            poll;                        // polling level (0 - no polling, 100 - aggressive polling)
        bool                strict_cpu;                  // strict cpu placement
        bool                paused;                      // start in paused state
    };

    struct anet_threadpool;     // forward declaration, see anet.c

    typedef struct anet_threadpool * anet_threadpool_t;

    ANET_API struct anet_threadpool_params anet_threadpool_params_default(int n_threads);
    ANET_API void                          anet_threadpool_params_init   (struct anet_threadpool_params * p, int n_threads);
    ANET_API bool                          anet_threadpool_params_match  (const struct anet_threadpool_params * p0, const struct anet_threadpool_params * p1);

#ifdef  __cplusplus
}
#endif
