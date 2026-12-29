#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "mm.cuh"
#include "mmid.cuh"
#include "quantize-types.cuh"

#include <climits>

#define MMQ_DP4A_MAX_BATCH_SIZE 64 // Max. batch size to use for dp4a MMQ kernels when FP16 tensor cores are available.
#define MMQ_ITER_K             256
#define MMQ_ITER_K_FP4         512
#define MMQ_NWARPS               8

// Decouple shared memory tile sizes from WARP_SIZE to allow for different warp sizes.
// The K dimension of the tiles has either,
// 1*MMQ_TILE_NE_K==32 (always for TILE_Y_K) or 2*MMQ_TILE_NE_K==64 (typically for TILE_X_K),
// 32 bit elements for the quantized data (does not include scales).
// In other words, the size of the quantized data in the K dimension is a multiple of MMQ_TILE_NE_K.
// The final tile size in K direction is padded to avoid shared memory bank conflicts,
// in terms of 32 bit elements that means K % 2 == 1 for dp4a or K % 8 == 4 for mma.
#define MMQ_TILE_NE_K 32

// block_q8_1_mmq has (128 8-bit ints == 32 32-bit ints + 4 32-bit scales)
#define MMQ_TILE_Y_K     (MMQ_TILE_NE_K + MMQ_TILE_NE_K / QI8_1)
#define MMQ_TILE_Y_FP4_K MMQ_TILE_Y_K

enum anet_cuda_mmq_sram_layout {
    ANET_CUDA_MMQ_SRAM_LAYOUT_Q4_0,
    ANET_CUDA_MMQ_SRAM_LAYOUT_Q4_1,
    ANET_CUDA_MMQ_SRAM_LAYOUT_Q8_0,
    ANET_CUDA_MMQ_SRAM_LAYOUT_Q8_1,
    ANET_CUDA_MMQ_SRAM_LAYOUT_Q3_K,
    ANET_CUDA_MMQ_SRAM_LAYOUT_Q6_K,
    ANET_CUDA_MMQ_SRAM_LAYOUT_FP4,   // MXFP4 and NVFP4 on Blackwell.
    ANET_CUDA_MMQ_SRAM_LAYOUT_NVFP4, // Generic NVFP4
};

static constexpr __host__ __device__ int anet_cuda_mmq_get_sram_stride_base(anet_cuda_mmq_sram_layout sram_layout) {
    switch (sram_layout) {
        case ANET_CUDA_MMQ_SRAM_LAYOUT_Q4_0:
            return MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI4_0;
        case ANET_CUDA_MMQ_SRAM_LAYOUT_Q4_1:
            return MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI4_1;
        case ANET_CUDA_MMQ_SRAM_LAYOUT_Q8_0:
            return 2*MMQ_TILE_NE_K + 2*MMQ_TILE_NE_K/QI8_0;
        case ANET_CUDA_MMQ_SRAM_LAYOUT_Q8_1:
            return 2*MMQ_TILE_NE_K + 2*MMQ_TILE_NE_K/QI8_1;
        case ANET_CUDA_MMQ_SRAM_LAYOUT_Q3_K:
            return 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/2;
        case ANET_CUDA_MMQ_SRAM_LAYOUT_Q6_K:
            return 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI6_K   + MMQ_TILE_NE_K/8;
        case ANET_CUDA_MMQ_SRAM_LAYOUT_FP4:
            return 2*MMQ_TILE_NE_K + 8;
        case ANET_CUDA_MMQ_SRAM_LAYOUT_NVFP4:
            return 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/2;
        default:
            return -1;
    }
}

static __host__ int anet_cuda_mmq_get_sram_padding(const anet_cuda_mmq_sram_layout sram_layout, const int cc) {
    return (ANET_CUDA_CC_IS_NVIDIA(cc) && anet_cuda_highest_compiled_arch(cc) < ANET_CUDA_CC_VOLTA) ||
        ANET_CUDA_CC_IS_RDNA1(cc) || ANET_CUDA_CC_IS_RDNA2(cc) ||
        sram_layout == ANET_CUDA_MMQ_SRAM_LAYOUT_Q4_0 || sram_layout == ANET_CUDA_MMQ_SRAM_LAYOUT_Q4_1 ? 1 : 4;
}

static constexpr __device__ int anet_cuda_mmq_get_sram_padding(const anet_cuda_mmq_sram_layout sram_layout) {
#if (!defined(ANET_USE_HIP) && !defined(ANET_USE_MUSA) && __CUDA_ARCH__ < ANET_CUDA_CC_VOLTA) || defined(RDNA1) || defined(RDNA2)
    ANET_UNUSED(sram_layout);
    return 1;
#else
    return sram_layout == ANET_CUDA_MMQ_SRAM_LAYOUT_Q4_0 || sram_layout == ANET_CUDA_MMQ_SRAM_LAYOUT_Q4_1 ? 1 : 4;
#endif // (!defined(ANET_USE_HIP) && !defined(ANET_USE_MUSA) && __CUDA_ARCH__ < ANET_CUDA_CC_VOLTA) || defined(RDNA1) || defined(RDNA2)
}

static constexpr __host__ __device__ int anet_cuda_mmq_calc_sram_stride(anet_cuda_mmq_sram_layout sram_layout, int padding) {
    return ((anet_cuda_mmq_get_sram_stride_base(sram_layout) + padding - 1) / (2*padding)) * (2*padding) + padding;
}

static_assert(anet_cuda_mmq_calc_sram_stride(ANET_CUDA_MMQ_SRAM_LAYOUT_FP4, 4) == anet_cuda_mmq_calc_sram_stride(ANET_CUDA_MMQ_SRAM_LAYOUT_Q8_1, 4), "Wrong tile size for MXFP4");

// Config options for the MMQ kernel.
// Should not affect results, only speed/register pressure/shared memory use.
struct anet_cuda_mmq_config {
    anet_type                 type;        // src0->type
    int                       nthreads;    // Number of threads per CUDA block.
    int                       occupancy;   // Targeted occupancy for the MMA kernel.
    int                       I;           // SRAM tile width in src0->ne[1]/dst->ne[0] direction.
    int                       J;           // SRAM tile width in src1->ne[1]/dst->ne[1] direction.
    anet_cuda_mmq_sram_layout sram_layout; // SRAM tile length in src0->ne[0]/src1->ne[0] direction (physical 32 bit elements).
    int                       K_vram;      // VRAM tile length in src0->ne[0]/src1->ne[0] direction (logical elements).
    bool                      stream_k;    // Whether or not to use stream-k decomposition.
    bool                      fallback;    // Whether a fallback for out-of-bounds check in src0->ne[1] direction is needed.
    int                       nstages;     // Number of cp.async pipeline stages, 0 for the regular kernel.

    constexpr __host__ __device__ anet_cuda_mmq_config(
            anet_type type, int nthreads, int occupancy, int I, int J, anet_cuda_mmq_sram_layout sram_layout, int K_vram, bool stream_k, bool fallback,
            int nstages = 0) :
        type(type), nthreads(nthreads), occupancy(occupancy), I(I), J(J), sram_layout(sram_layout), K_vram(K_vram), stream_k(stream_k), fallback(fallback),
        nstages(nstages) {}

    constexpr __device__ int rows_per_warp() const {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        return 16;
#else
        return J >= 48 && J % 16 == 0 ? 32 : 16;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

    __host__ bool use_mma(const int cc) const {
        return amd_mfma_available(cc) || amd_wmma_available(cc) || turing_mma_available(cc);
    }

    constexpr __device__ bool use_mma() const {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)
        return true;
#else
        return false;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)
    }
};

#define CASE(type_, nthreads_, occupancy_, I_, J_, sram_layout_, K_vram_, stream_k_, fallback_)                                           \
    if (type == (type_) && J == (J_) && fallback == (fallback_)) {                                                                        \
        static_assert((nthreads_) %  32 == 0 && (nthreads_)       <= 512, "bad nthreads");                                                \
        static_assert(                          (occupancy_)      <=   8, "bad occupancy");                                               \
        static_assert((I_)        %  32 == 0,                             "bad I");                                                       \
        static_assert((J_)        %   8 == 0 && (J_)              <= 128, "bad J");                                                       \
        static_assert((K_vram_)   % 256 == 0,                             "bad K_vram");                                                  \
        return anet_cuda_mmq_config((type_), (nthreads_), (occupancy_), (I_), (J_), (sram_layout_), (K_vram_), (stream_k_), (fallback_)); \
    }                                                                                                                                     \

// Pipelined configs: no stream-k, no fallback.
#define CASE_NSTAGES(type_, nthreads_, occupancy_, I_, J_, sram_layout_, K_vram_, nstages_)                                       \
    if (type == (type_) && J == (J_) && !fallback && nstages == (nstages_)) {                                                    \
        static_assert((nthreads_) %  32 == 0 && (nthreads_)       <= 512, "bad nthreads");                                       \
        static_assert((J_)        %   8 == 0 && (J_)              <= 128, "bad J");                                              \
        static_assert((K_vram_)   % 256 == 0,                             "bad K_vram");                                         \
        static_assert((nstages_)  >=  2,                                  "bad nstages");                                        \
        return anet_cuda_mmq_config((type_), (nthreads_), (occupancy_), (I_), (J_), (sram_layout_), (K_vram_), false, false, (nstages_)); \
    }                                                                                                                            \

#include "mmq-config-pascal-older.cuh"
#include "mmq-config-pascal-dp4a.cuh"
#include "mmq-config-volta.cuh"
#include "mmq-config-ampere.cuh"
#include "mmq-config-blackwell.cuh"

#ifdef ANET_USE_HIP
#include "mmq-config-gcn.cuh"
#include "mmq-config-cdna.cuh"
#include "mmq-config-rdna2.cuh"
#include "mmq-config-rdna3.cuh"
#include "mmq-config-rdna3-5.cuh"
#include "mmq-config-rdna4.cuh"
#endif // ANET_USE_HIP

#undef CASE
#undef CASE_NSTAGES

static constexpr __host__ anet_cuda_mmq_config anet_cuda_mmq_get_config(
        const anet_type type, const int J, const bool fallback, const int cc, const anet_prec prec_src1, const int nstages = 0) {
    if (nstages != 0) {
        if (blackwell_mma_available(cc) && prec_src1 == ANET_PREC_Q8) {
            return anet_cuda_mmq_get_config_blackwell_nstages(type, J, fallback, nstages);
        }
        return anet_cuda_mmq_config(ANET_TYPE_COUNT, 256, 1, 128, 64, ANET_CUDA_MMQ_SRAM_LAYOUT_Q8_0, 256, false, true);
    }
#ifdef ANET_USE_HGGC
    if (ANET_CUDA_CC_IS_HGGC(cc)) {
        return anet_cuda_mmq_get_config_pascal_older(type, J, fallback);
    }
#endif // ANET_USE_HGGC
#ifdef ANET_USE_HIP
    if (ANET_CUDA_CC_IS_AMD(cc)) {
        if (ANET_CUDA_CC_IS_GCN(cc)) {
            return anet_cuda_mmq_get_config_gcn(type, J, fallback);
        }
        if (ANET_CUDA_CC_IS_CDNA(cc)) {
            return anet_cuda_mmq_get_config_cdna(type, J, fallback);
        }
        if (ANET_CUDA_CC_IS_RDNA4(cc)) {
            return anet_cuda_mmq_get_config_rdna4(type, J, fallback);
        }
        if (ANET_CUDA_CC_IS_RDNA4_M(cc)) {
            return anet_cuda_mmq_get_config_rdna3_5(type, J, fallback);
        }
        if (ANET_CUDA_CC_IS_RDNA3_5(cc)) {
            return anet_cuda_mmq_get_config_rdna3_5(type, J, fallback);
        }
        if (ANET_CUDA_CC_IS_RDNA3(cc)) {  // covers RDNA 3.0
            return anet_cuda_mmq_get_config_rdna3(type, J, fallback);
        }
        return anet_cuda_mmq_get_config_rdna2(type, J, fallback);
    }
#endif // ANET_USE_HIP
    if (blackwell_mma_available(cc)) {
        // only src1 at Q4 uses the native FP4 config, higher precisions keep src1 at Q8_1
        if (prec_src1 != ANET_PREC_Q4 && (type == ANET_TYPE_NVFP4 || type == ANET_TYPE_MXFP4)) {
            return anet_cuda_mmq_get_config_ampere(type, J, fallback);
        }
        return anet_cuda_mmq_get_config_blackwell(type, J, fallback);
    }
    if (anet_cuda_highest_compiled_arch(cc) >= ANET_CUDA_CC_TURING) {
        return anet_cuda_mmq_get_config_ampere(type, J, fallback);
    }
    if (anet_cuda_highest_compiled_arch(cc) >= ANET_CUDA_CC_VOLTA) {
        return anet_cuda_mmq_get_config_volta(type, J, fallback);
    }
    if (anet_cuda_highest_compiled_arch(cc) >= ANET_CUDA_CC_DP4A) {
        return anet_cuda_mmq_get_config_pascal_dp4a(type, J, fallback);
    }
    return anet_cuda_mmq_get_config_pascal_older(type, J, fallback);
}

static constexpr __device__ anet_cuda_mmq_config anet_cuda_mmq_get_config(anet_type type, int J, bool fallback, anet_prec prec_src1) {
#ifdef ANET_USE_HIP
#ifdef GCN
    return anet_cuda_mmq_get_config_gcn(type, J, fallback);
#elif defined(CDNA)
    return anet_cuda_mmq_get_config_cdna(type, J, fallback);
#elif defined(RDNA4)
    return anet_cuda_mmq_get_config_rdna4(type, J, fallback);
#elif defined(RDNA4_M)
    return anet_cuda_mmq_get_config_rdna3_5(type, J, fallback);
#elif defined(RDNA3_5)
    return anet_cuda_mmq_get_config_rdna3_5(type, J, fallback);
#elif defined(RDNA3)
    return anet_cuda_mmq_get_config_rdna3(type, J, fallback);
#else
    return anet_cuda_mmq_get_config_rdna2(type, J, fallback);
#endif // CDNA
#else
#ifdef BLACKWELL_MMA_AVAILABLE
    // only src1 at Q4 uses the native FP4 config, higher precisions keep src1 at Q8_1
    if (prec_src1 != ANET_PREC_Q4 && (type == ANET_TYPE_NVFP4 || type == ANET_TYPE_MXFP4)) {
        return anet_cuda_mmq_get_config_ampere(type, J, fallback);
    }
    return anet_cuda_mmq_get_config_blackwell(type, J, fallback);
#elif defined(TURING_MMA_AVAILABLE)
    return anet_cuda_mmq_get_config_ampere(type, J, fallback);
#elif !defined(ANET_USE_HGGC) && !defined(ANET_USE_MUSA) && __CUDA_ARCH__ >= ANET_CUDA_CC_VOLTA
    return anet_cuda_mmq_get_config_volta(type, J, fallback);
#elif !defined(ANET_USE_HGGC) && !defined(ANET_USE_MUSA) && __CUDA_ARCH__ >= ANET_CUDA_CC_DP4A
    return anet_cuda_mmq_get_config_pascal_dp4a(type, J, fallback);
#else
    return anet_cuda_mmq_get_config_pascal_older(type, J, fallback);
#endif // BLACKWELL_MMA_AVAILABLE
#endif // ANET_USE_HIP
    ANET_UNUSED_VARS(type, J, fallback, prec_src1);
}

static __host__ int anet_cuda_mmq_get_type(const anet_type type, const int J, const bool fallback, const int cc, const anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, cc, prec_src1).type;
}

static constexpr __device__ int anet_cuda_mmq_get_type(anet_type type, int J, bool fallback, anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, prec_src1).type;
}

static constexpr __device__ int anet_cuda_mmq_get_nthreads(anet_type type, int J, bool fallback, anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, prec_src1).nthreads;
}

static constexpr __device__ int anet_cuda_mmq_get_occupancy(anet_type type, int J, bool fallback, anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, prec_src1).occupancy;
}

static __host__ int anet_cuda_mmq_get_I(const anet_type type, const int J, const bool fallback, const int cc, const anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, cc, prec_src1).I;
}

static constexpr __device__ int anet_cuda_mmq_get_I(anet_type type, int J, bool fallback, anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, prec_src1).I;
}

static __host__ int anet_cuda_mmq_get_J(const anet_type type, const int J, const bool fallback, const int cc, const anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, cc, prec_src1).J;
}

static constexpr __device__ int anet_cuda_mmq_get_J(anet_type type, int J, bool fallback, anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, prec_src1).J;
}

static __host__ anet_cuda_mmq_sram_layout anet_cuda_mmq_get_sram_layout(const anet_type type, const int J, const bool fallback, const int cc, const anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, cc, prec_src1).sram_layout;
}

static constexpr __device__ anet_cuda_mmq_sram_layout anet_cuda_mmq_get_sram_layout(anet_type type, int J, bool fallback, anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, prec_src1).sram_layout;
}

static __host__ int anet_cuda_mmq_get_K_vram(const anet_type type, const int J, const bool fallback, const int cc, const anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, cc, prec_src1).K_vram;
}

static constexpr __device__ int anet_cuda_mmq_get_K_vram(anet_type type, int J, bool fallback, anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, prec_src1).K_vram;
}

static __host__ bool anet_cuda_mmq_get_stream_k(const anet_type type, const int J, const bool fallback, const int cc, const anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, cc, prec_src1).stream_k;
}

static constexpr __device__ bool anet_cuda_mmq_get_stream_k(anet_type type, int J, bool fallback, anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, prec_src1).stream_k;
}

static __host__ int anet_cuda_mmq_get_fallback(const anet_type type, const int J, const bool fallback, const int cc, const anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, cc, prec_src1).fallback;
}

static constexpr __device__ int anet_cuda_mmq_get_fallback(anet_type type, int J, bool fallback, anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, prec_src1).fallback;
}

// ---------------------------------------------------------------------------------------------

static __host__ int anet_cuda_mmq_get_sram_stride(const anet_type type, const int J, const bool fallback, const int cc, const anet_prec prec_src1) {
    const anet_cuda_mmq_sram_layout sram_layout = anet_cuda_mmq_get_sram_layout(type, J, fallback, cc, prec_src1);
    return anet_cuda_mmq_calc_sram_stride(sram_layout, anet_cuda_mmq_get_sram_padding(sram_layout, cc));
}

static constexpr __device__ int anet_cuda_mmq_get_sram_stride(anet_type type, int J, bool fallback, anet_prec prec_src1) {
    const anet_cuda_mmq_sram_layout sram_layout = anet_cuda_mmq_get_sram_layout(type, J, fallback, prec_src1);
    return anet_cuda_mmq_calc_sram_stride(sram_layout, anet_cuda_mmq_get_sram_padding(sram_layout));
}

static constexpr __device__ bool anet_cuda_mmq_get_sram_staggered(anet_type type, int J, bool fallback, anet_prec prec_src1) {
    const anet_cuda_mmq_config config = anet_cuda_mmq_get_config(type, J, fallback, prec_src1);
    return !config.use_mma() && anet_cuda_mmq_get_sram_padding(config.sram_layout) == 4;
}

static constexpr __device__ int anet_cuda_mmq_get_rows_per_warp(anet_type type, int J, bool fallback, anet_prec prec_src1) {
    return anet_cuda_mmq_get_config(type, J, fallback, prec_src1).rows_per_warp();
}

static __host__ int anet_cuda_mmq_get_nbytes_shared_x(const anet_cuda_mmq_config & config, const int cc) {
    return config.I * anet_cuda_mmq_calc_sram_stride(config.sram_layout, anet_cuda_mmq_get_sram_padding(config.sram_layout, cc)) * 4;
}

struct mmq_args {
    const char * x; anet_type type_x; const int * y; const int32_t * ids_dst;
    const anet_cuda_mm_id_tile_spec * tile_spec; void * dst; anet_type type_dst; const float * y_scale;
    int64_t ncols_x; int64_t nrows_x; int64_t ncols_dst; int64_t stride_row_x; int64_t ncols_y; int64_t nrows_dst;
    int64_t nchannels_x; int64_t nchannels_y; int64_t stride_channel_x; int64_t stride_channel_y; int64_t stride_channel_dst;
    int64_t nsamples_x; int64_t nsamples_y; int64_t stride_sample_x; int64_t stride_sample_y; int64_t stride_sample_dst;
    int64_t ntj;
    int J_best; // Tile width in ne11(dense)/ne12(MoE) direction to use for optimal performance.
    anet_cuda_mm_fusion_args_device fusion = {}; // gate != nullptr selects the fused gate/up/GLU path
    int nstages = 0; // Number of pipeline stages of the selected config.
};

static size_t mmq_get_nbytes_shared(const anet_cuda_mmq_config & config, const int cc) {
    const size_t nbs_ids = config.J*sizeof(int);
    const size_t nbs_x = anet_cuda_mmq_get_nbytes_shared_x(config, cc);
    const size_t nbs_y = config.J * (sizeof(block_q8_1_mmq));
    return nbs_ids + nbs_x + ANET_PAD(nbs_y, config.nthreads*sizeof(int));
}

// Pipelined MoE kernel, see mul_mat_q_kq_pipe_moe.
static constexpr int ANET_CUDA_MMQ_KQ_PIPE_I = 128;
// Smallest mean number of tokens per expert for the pipelined MoE kernel.
static constexpr int ANET_CUDA_MMQ_KQ_PIPE_J_MIN = 8;

// Bytes of one weight row per K step of 256 values, and the copy width.
static constexpr __host__ __device__ int anet_cuda_mmq_kq_pipe_row_nbytes(const anet_type type) {
    return type == ANET_TYPE_Q4_K   ? (int) sizeof(block_q4_K)   :
           type == ANET_TYPE_Q5_K   ? (int) sizeof(block_q5_K)   :
           type == ANET_TYPE_IQ4_XS ? (int) sizeof(block_iq4_xs) : 0;
}

static constexpr __host__ __device__ int anet_cuda_mmq_kq_pipe_copy_nbytes(const anet_type type) {
    return anet_cuda_mmq_kq_pipe_row_nbytes(type) % 16 == 0 ? 16 : 8;
}

static constexpr __host__ __device__ int anet_cuda_mmq_kq_pipe_stage_nbytes(const anet_type type, const int J) {
    return ANET_CUDA_MMQ_KQ_PIPE_I*anet_cuda_mmq_kq_pipe_row_nbytes(type) + 2*J*(int) sizeof(block_q8_1_mmq);
}

static constexpr __host__ __device__ int anet_cuda_mmq_kq_pipe_tile_x_nbytes(const anet_cuda_mmq_config & config) {
    return config.I*anet_cuda_mmq_calc_sram_stride(config.sram_layout, 4)*4;
}

// Tile slots, ids_dst, the weight tile and the stages.
static constexpr __host__ __device__ int anet_cuda_mmq_kq_pipe_nbytes_shared(const anet_cuda_mmq_config & config) {
    return config.nstages*(16 + 4*config.J) + anet_cuda_mmq_kq_pipe_tile_x_nbytes(config) +
        config.nstages*anet_cuda_mmq_kq_pipe_stage_nbytes(config.type, config.J);
}

// Whether a MoE matmul can use the pipelined config.
static __host__ bool anet_cuda_mmq_moe_pipe_ok(
        const anet_cuda_mmq_config & config, const bool has_fusion, const void * x, const void * gate,
        const int64_t nrows_x, const int64_t ncols_x, const int64_t ncols_dst, const int64_t nchannels_x, const int nsm) {
    const int J = config.J;
    if (nrows_x % config.I != 0 || ncols_x % 256 != 0 || ncols_x/256 < 2 ||
            ncols_dst < (int64_t) ANET_CUDA_MMQ_KQ_PIPE_J_MIN*nchannels_x) {
        return false;
    }
    if (((uintptr_t) x | (uintptr_t) gate) % anet_cuda_mmq_kq_pipe_copy_nbytes(config.type) != 0) {
        return false;
    }
    const int64_t ntj    = (ncols_dst + J - 1)/J + nchannels_x;
    const int64_t nti    = nrows_x / (has_fusion ? config.I/2 : config.I);
    const int64_t ntiles = ntj*nti;
    const int64_t nwaves = (ntiles + nsm - 1)/nsm;
    return (has_fusion || 100*ntiles >= 90*nsm*nwaves) && ntiles < INT_MAX/2;
}

template <anet_type type, anet_prec prec_src1>
void mul_mat_q_case(anet_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);

#define DECL_MMQ_CASE(type)                                                        \
    template void mul_mat_q_case<type, ANET_PREC_Q8>(anet_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream)

// FP4 variant: uses native FP4 MMA instead of keeping src1 at Q8_1.
#define DECL_MMQ_CASE_W4A4(type)                                                   \
    template void mul_mat_q_case<type, ANET_PREC_Q4>(anet_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream)

extern DECL_MMQ_CASE(ANET_TYPE_Q1_0);
extern DECL_MMQ_CASE(ANET_TYPE_Q2_0);
extern DECL_MMQ_CASE(ANET_TYPE_TQ1_0);
extern DECL_MMQ_CASE(ANET_TYPE_TQ2_0);
extern DECL_MMQ_CASE(ANET_TYPE_Q4_0);
extern DECL_MMQ_CASE(ANET_TYPE_Q4_1);
extern DECL_MMQ_CASE(ANET_TYPE_Q5_0);
extern DECL_MMQ_CASE(ANET_TYPE_Q5_1);
extern DECL_MMQ_CASE(ANET_TYPE_Q8_0);
// -----------------------------------------
extern DECL_MMQ_CASE(ANET_TYPE_Q2_K);
extern DECL_MMQ_CASE(ANET_TYPE_Q3_K);
extern DECL_MMQ_CASE(ANET_TYPE_Q4_K);
extern DECL_MMQ_CASE(ANET_TYPE_Q5_K);
extern DECL_MMQ_CASE(ANET_TYPE_Q6_K);
// -----------------------------------------
extern DECL_MMQ_CASE(ANET_TYPE_IQ1_S);
extern DECL_MMQ_CASE(ANET_TYPE_IQ2_XXS);
extern DECL_MMQ_CASE(ANET_TYPE_IQ2_XS);
extern DECL_MMQ_CASE(ANET_TYPE_IQ2_S);
extern DECL_MMQ_CASE(ANET_TYPE_IQ3_XXS);
extern DECL_MMQ_CASE(ANET_TYPE_IQ3_S);
extern DECL_MMQ_CASE(ANET_TYPE_IQ4_NL);
extern DECL_MMQ_CASE(ANET_TYPE_IQ4_XS);
// -----------------------------------------
extern DECL_MMQ_CASE(ANET_TYPE_MXFP4);
extern DECL_MMQ_CASE(ANET_TYPE_NVFP4);
extern DECL_MMQ_CASE_W4A4(ANET_TYPE_MXFP4);
extern DECL_MMQ_CASE_W4A4(ANET_TYPE_NVFP4);
