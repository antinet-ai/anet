#pragma once

#include "anet.h"
#include "anet-impl.h"
#include "anet-cuda.h"

#include <cassert>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(ANET_USE_HIP)
#define ANET_COMMON_DECL_HIP
#define ANET_COMMON_IMPL_HIP
#else
#define ANET_COMMON_DECL_CUDA
#define ANET_COMMON_IMPL_CUDA
#if defined(ANET_USE_MUSA)
#define ANET_COMMON_DECL_MUSA
#define ANET_COMMON_IMPL_MUSA
#elif defined(ANET_USE_HGGC)
#define ANET_COMMON_DECL_HGGC
#define ANET_COMMON_IMPL_HGGC
#endif
#endif

#if defined(ANET_USE_HIP)
#include "vendors/hip.h"
#elif defined(ANET_USE_MUSA)
#include "vendors/musa.h"
#elif defined(ANET_USE_HGGC)
#include "vendors/hggc.h"
#else
#include "vendors/cuda.h"
#endif // defined(ANET_USE_HIP)

#include "anet-common.h"

#define STRINGIZE_IMPL(...) #__VA_ARGS__
#define STRINGIZE(...) STRINGIZE_IMPL(__VA_ARGS__)

#define WARP_SIZE 32
#define CUDART_HMAX   11070 // CUDA 11.7, min. ver. for which __hmax and __hmax2 are known to work (may be higher than needed)
#define CUDART_HMASK  12000 // CUDA 12.0, min. ver. for half2 -> uint mask comparisons

#define ANET_CUDA_CC_PASCAL          600
#define ANET_CUDA_CC_DP4A            610 // minimum compute capability for __dp4a, an intrinsic for byte-wise dot products
#define ANET_CUDA_CC_VOLTA           700
#define ANET_CUDA_CC_TURING          750
#define ANET_CUDA_CC_AMPERE          800
#define ANET_CUDA_CC_AMPERE_GA10X    860
#define ANET_CUDA_CC_ORIN            870
#define ANET_CUDA_CC_ADA_LOVELACE    890
#define ANET_CUDA_CC_HOPPER          900
// While BW spans CC 1000, 1100 & 1200, we are integrating Tensor Core instructions available to 1200 family, see
// https://docs.nvidia.com/cutlass/media/docs/cpp/blackwell_functionality.html#blackwell-sm120-gemms
#define ANET_CUDA_CC_BLACKWELL       1200
#define ANET_CUDA_CC_GB10            1210
#define ANET_CUDA_CC_RUBIN           1300
#define ANET_CUDA_CC_OFFSET_AMD      0x1000000
#define ANET_CUDA_CC_OFFSET_HGGC     0x0800000
#define ANET_CUDA_CC_OFFSET_MTHREADS 0x0100000
#define ANET_CUDA_CC_IS_NVIDIA(cc)   (cc < ANET_CUDA_CC_OFFSET_MTHREADS)

// AMD
// GCN/CDNA, wave size is 64
#define ANET_CUDA_CC_GCN4       (ANET_CUDA_CC_OFFSET_AMD + 0x803)  // Tonga, Fiji, Polaris, minimum for fast fp16
#define ANET_CUDA_CC_VEGA       (ANET_CUDA_CC_OFFSET_AMD + 0x900)  // Vega56/64, minimum for fp16 dual issue
#define ANET_CUDA_CC_VEGA20     (ANET_CUDA_CC_OFFSET_AMD + 0x906)  // MI50/Radeon VII, minimum for dp4a
#define ANET_CUDA_CC_GFX909     (ANET_CUDA_CC_OFFSET_AMD + 0x909)  // GCN APU
#define ANET_CUDA_CC_GFX90C     (ANET_CUDA_CC_OFFSET_AMD + 0x90c)  // GCN APU
#define ANET_CUDA_CC_CDNA1      (ANET_CUDA_CC_OFFSET_AMD + 0x908)  // MI100, minimum for MFMA, acc registers
#define ANET_CUDA_CC_CDNA2      (ANET_CUDA_CC_OFFSET_AMD + 0x90a)  // MI210 (gfx90a), minimum acc register renaming
#define ANET_CUDA_CC_CDNA3      (ANET_CUDA_CC_OFFSET_AMD + 0x942)  // MI300
#define ANET_CUDA_CC_CDNA4      (ANET_CUDA_CC_OFFSET_AMD + 0x950)  // MI350X/MI355X

// RDNA removes MFMA, dp4a, xnack, acc registers, wave size is 32
#define ANET_CUDA_CC_RDNA1      (ANET_CUDA_CC_OFFSET_AMD + 0x1010) // RX 5000
#define ANET_CUDA_CC_RDNA2      (ANET_CUDA_CC_OFFSET_AMD + 0x1030) // RX 6000, minimum for dp4a
#define ANET_CUDA_CC_RDNA3      (ANET_CUDA_CC_OFFSET_AMD + 0x1100) // RX 7000, minimum for WMMA
#define ANET_CUDA_CC_RDNA3_5    (ANET_CUDA_CC_OFFSET_AMD + 0x1150) // AI 370, AI Max 395 laptops.
#define ANET_CUDA_CC_RDNA4_M    (ANET_CUDA_CC_OFFSET_AMD + 0x1170) // gfx117X
#define ANET_CUDA_CC_RDNA4      (ANET_CUDA_CC_OFFSET_AMD + 0x1200) // RX 9000

#define ANET_CUDA_CC_IS_AMD(cc)     (cc >= ANET_CUDA_CC_OFFSET_AMD)
#define ANET_CUDA_CC_IS_RDNA(cc)    (cc >= ANET_CUDA_CC_RDNA1)
#define ANET_CUDA_CC_IS_RDNA1(cc)   (cc >= ANET_CUDA_CC_RDNA1 && cc < ANET_CUDA_CC_RDNA2)
#define ANET_CUDA_CC_IS_RDNA2(cc)   (cc >= ANET_CUDA_CC_RDNA2 && cc < ANET_CUDA_CC_RDNA3)
#define ANET_CUDA_CC_IS_RDNA3_0(cc) (cc >= ANET_CUDA_CC_RDNA3 && cc < ANET_CUDA_CC_RDNA3_5)
#define ANET_CUDA_CC_IS_RDNA3_5(cc) (cc >= ANET_CUDA_CC_RDNA3_5 && cc < ANET_CUDA_CC_RDNA4_M)
#define ANET_CUDA_CC_IS_RDNA3(cc)   (ANET_CUDA_CC_IS_RDNA3_0(cc) || ANET_CUDA_CC_IS_RDNA3_5(cc))
#define ANET_CUDA_CC_IS_RDNA4_M(cc) (cc >= ANET_CUDA_CC_RDNA4_M && cc < ANET_CUDA_CC_RDNA4)
#define ANET_CUDA_CC_IS_RDNA4(cc)   (cc >= ANET_CUDA_CC_RDNA4)
#define ANET_CUDA_CC_IS_GCN_APU(cc) ((cc) == ANET_CUDA_CC_GFX909 || (cc) == ANET_CUDA_CC_GFX90C)
#define ANET_CUDA_CC_IS_GCN(cc)     ((cc > ANET_CUDA_CC_OFFSET_AMD && cc < ANET_CUDA_CC_CDNA1) || ANET_CUDA_CC_IS_GCN_APU(cc))
#define ANET_CUDA_CC_IS_CDNA(cc)    (!ANET_CUDA_CC_IS_GCN_APU(cc) && cc >= ANET_CUDA_CC_CDNA1 && cc < ANET_CUDA_CC_RDNA1)
#define ANET_CUDA_CC_IS_CDNA1(cc)   (ANET_CUDA_CC_IS_CDNA(cc) && cc >= ANET_CUDA_CC_CDNA1 && cc < ANET_CUDA_CC_CDNA2)
#define ANET_CUDA_CC_IS_CDNA2(cc)   (ANET_CUDA_CC_IS_CDNA(cc) && cc >= ANET_CUDA_CC_CDNA2 && cc < ANET_CUDA_CC_CDNA3)
#define ANET_CUDA_CC_IS_CDNA3(cc)   (ANET_CUDA_CC_IS_CDNA(cc) && cc >= ANET_CUDA_CC_CDNA3 && cc < ANET_CUDA_CC_CDNA4)
#define ANET_CUDA_CC_IS_CDNA4(cc)   (ANET_CUDA_CC_IS_CDNA(cc) && cc >= ANET_CUDA_CC_CDNA4 && cc < ANET_CUDA_CC_RDNA1)

// Moore Threads
#define MUSART_HMASK 40300 // MUSA rc4.3, min. ver. for half2 -> uint mask comparisons

#define ANET_CUDA_CC_QY1 (ANET_CUDA_CC_OFFSET_MTHREADS + 0x210) // MTT S80, MTT S3000
#define ANET_CUDA_CC_QY2 (ANET_CUDA_CC_OFFSET_MTHREADS + 0x220) // MTT S4000
#define ANET_CUDA_CC_PH1 (ANET_CUDA_CC_OFFSET_MTHREADS + 0x310) // MTT S5000

#define ANET_CUDA_CC_IS_MTHREADS(cc) (cc >= ANET_CUDA_CC_OFFSET_MTHREADS && cc < ANET_CUDA_CC_OFFSET_HGGC)
#define ANET_CUDA_CC_IS_QY1(cc)      (cc >= ANET_CUDA_CC_QY1 && cc < ANET_CUDA_CC_QY2)
#define ANET_CUDA_CC_IS_QY2(cc)      (cc >= ANET_CUDA_CC_QY2 && cc < ANET_CUDA_CC_PH1)
#define ANET_CUDA_CC_IS_PH1(cc)      (cc >= ANET_CUDA_CC_PH1)

// HGGC
#define ANET_CUDA_CC_IS_HGGC(cc)      (cc >= ANET_CUDA_CC_OFFSET_HGGC && cc < ANET_CUDA_CC_OFFSET_AMD)

#if !defined(ANET_USE_HIP) && (defined(ANET_USE_HGGC) || defined(ANET_USE_MUSA) || CUDART_VERSION >= 11070)
#    define ANET_CUDA_USE_CUB
#endif  // !defined(ANET_USE_HIP) && (defined(ANET_USE_HGGC) || defined(ANET_USE_MUSA) || CUDART_VERSION >= 11070)

// PDL host-side support (cudaLaunchKernelEx) requires CUDART >= 11.8.
// However, this has been bugged in CTK < 12.3 for MSVC builds, see
// __CUDA_ARCH__  is undefined in host passes; GPU arch check happens in device-side code.
#if !defined(ANET_USE_HIP) && !defined(ANET_USE_MUSA) && !defined(ANET_USE_HGGC) && \
    (CUDART_VERSION >= 12030 || (!(defined(_MSC_VER) && !defined(__clang__)) && CUDART_VERSION >= 11080))
#    define ANET_CUDA_USE_PDL
#endif  // !defined(ANET_USE_HIP) && !defined(ANET_USE_MUSA) && !defined(ANET_USE_HGGC) && (CUDART_VERSION >= 12030 || (!(defined(_MSC_VER) && !defined(__clang__)) && CUDART_VERSION >= 11080))

constexpr anet_cuda_thread_mask_t ANET_CUDA_FULL_THREAD_MASK = (anet_cuda_thread_mask_t)0xffffffffffffffffULL;

static __device__ __forceinline__ void anet_cuda_syncwarp() {
#ifndef ANET_USE_HIP
    __syncwarp();
#endif // ANET_USE_HIP
}

// PDL and __restrict__ need to be mutually exclusive, see
# if (defined(ANET_CUDA_USE_PDL) && __CUDA_ARCH__ >= ANET_CUDA_CC_HOPPER)
# define ANET_CUDA_RESTRICT
# else
# define ANET_CUDA_RESTRICT __restrict__
# endif // defined(ANET_CUDA_USE_PDL) && __CUDA_ARCH__ >= ANET_CUDA_CC_HOPPER

// ---------------------------------------------------------------------------------------------------------

#define MATRIX_ROW_PADDING 512 // last row of quant. matrices is a multiple of this to avoid out-of-bounds memory accesses

#define ANET_CUDA_MAX_STREAMS 8

[[noreturn]]
void anet_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg);

void anet_cuda_set_device(int device);
int anet_cuda_get_device();

#define CUDA_CHECK_GEN(err, success, error_fn)                                      \
     do {                                                                           \
        auto err_ = (err);                                                          \
        if (err_ != (success)) {                                                    \
            anet_cuda_error(#err, __func__, __FILE__, __LINE__, error_fn(err_));    \
        }                                                                           \
    } while (0)

#define CUDA_CHECK(err) CUDA_CHECK_GEN(err, cudaSuccess, cudaGetErrorString)

#if !defined(ANET_USE_HIP)
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes)                                                       \
        do {                                                                                                   \
            static bool shared_memory_limit_raised[ANET_CUDA_MAX_DEVICES] = { false };                         \
            const int   id                                                = anet_cuda_get_device();            \
            if (!shared_memory_limit_raised[id]) {                                                             \
                CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes)); \
                shared_memory_limit_raised[id] = true;                                                         \
            }                                                                                                  \
        } while (0)
#else
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes) \
        do {                                             \
            ANET_UNUSED(nbytes);                         \
        } while (0)
#endif // !defined(ANET_USE_HIP)

#if CUDART_VERSION >= 11010 || defined(ANET_USE_MUSA) || defined(ANET_USE_HGGC)
#define ANET_CUDA_ASSUME(x) __builtin_assume(x)
#else
#define ANET_CUDA_ASSUME(x)
#endif // CUDART_VERSION >= 11010 || defined(ANET_USE_HGGC)

#if (!defined(ANET_USE_HIP) && !defined(ANET_CUDA_NO_VMM)) || (defined(ANET_USE_HIP) && !defined(ANET_HIP_NO_VMM))
#define ANET_USE_VMM
#endif // (!defined(ANET_USE_HIP) && !defined(ANET_CUDA_NO_VMM)) || (defined(ANET_USE_HIP) && !defined(ANET_HIP_NO_VMM))

#if defined(ANET_USE_HIP) || defined(ANET_USE_MUSA) || __CUDA_ARCH__ >= ANET_CUDA_CC_PASCAL
#define FP16_AVAILABLE
#endif // defined(ANET_USE_HIP) || defined(ANET_USE_MUSA) || __CUDA_ARCH__ >= ANET_CUDA_CC_PASCAL

#if defined(FP16_AVAILABLE) && __CUDA_ARCH__ != 610
#define FAST_FP16_AVAILABLE
#endif // defined(FP16_AVAILABLE) && __CUDA_ARCH__ != 610

#if defined(ANET_USE_HIP) && defined(CDNA)
#define AMD_MFMA_AVAILABLE
#endif // defined(ANET_USE_HIP) && defined(CDNA)

#if defined(ANET_USE_HIP) && (defined(RDNA4) || defined(RDNA4_M))
#define AMD_WMMA_128B_AVAILABLE
#endif // defined(ANET_USE_HIP) && (defined(RDNA4) || defined(RDNA4_M))

#if defined(ANET_USE_HIP) && defined(RDNA3)
#define AMD_WMMA_256B_AVAILABLE
#endif // defined(ANET_USE_HIP) && defined(RDNA3)

#if defined(AMD_WMMA_128B_AVAILABLE) || defined(AMD_WMMA_256B_AVAILABLE)
#define AMD_WMMA_AVAILABLE
#endif // defined(AMD_WMMA_128B_AVAILABLE) || defined(AMD_WMMA_256B_AVAILABLE)

// The Volta instructions are in principle available on Turing or newer but they are effectively unusable:
#if !defined(ANET_USE_HIP) && __CUDA_ARCH__ == ANET_CUDA_CC_VOLTA
#define VOLTA_MMA_AVAILABLE
#endif // !defined(ANET_USE_HIP) && __CUDA_ARCH__ == ANET_CUDA_CC_VOLTA

#if !defined(ANET_USE_HIP) && !defined(ANET_USE_MUSA) && !defined(ANET_USE_HGGC) && __CUDA_ARCH__ >= ANET_CUDA_CC_TURING
#define TURING_MMA_AVAILABLE
#endif // !defined(ANET_USE_HIP) && !defined(ANET_USE_MUSA) && !defined(ANET_USE_HGGC) && __CUDA_ARCH__ >= ANET_CUDA_CC_TURING

#if !defined(ANET_USE_HIP) && !defined(ANET_USE_MUSA) && !defined(ANET_USE_HGGC) && __CUDA_ARCH__ >= ANET_CUDA_CC_AMPERE
#define AMPERE_MMA_AVAILABLE
#endif // !defined(ANET_USE_HIP) && !defined(ANET_USE_MUSA) && !defined(ANET_USE_HGGC) && __CUDA_ARCH__ >= ANET_CUDA_CC_AMPERE

#if !defined(ANET_USE_HIP) && __CUDA_ARCH__ >= ANET_CUDA_CC_BLACKWELL && __CUDA_ARCH__ < ANET_CUDA_CC_RUBIN
#    define BLACKWELL_MMA_AVAILABLE
#endif // !defined(ANET_USE_HIP) && __CUDA_ARCH__ >= ANET_CUDA_CC_BLACKWELL

#if !defined(ANET_USE_HIP) && !defined(ANET_USE_MUSA) && !defined(ANET_USE_HGGC) && __CUDA_ARCH__ >= ANET_CUDA_CC_AMPERE
#define CP_ASYNC_AVAILABLE
#endif // !defined(ANET_USE_HIP) && !defined(ANET_USE_MUSA) && !defined(ANET_USE_HGGC) && __CUDA_ARCH__ >= ANET_CUDA_CC_AMPERE

#if !defined(ANET_CUDA_NO_FA) && !(defined(ANET_USE_MUSA) && __MUSA_ARCH__ < 220)
#define FLASH_ATTN_AVAILABLE
#endif // !defined(ANET_CUDA_NO_FA) && !(defined(ANET_USE_MUSA) && __MUSA_ARCH__ < 220)

static constexpr __device__ int anet_cuda_get_physical_warp_size() {
#if defined(ANET_USE_HIP) && (defined(__GFX9__) || defined(__GFX8__))
    return 64;
#else
    return 32;
#endif // defined(ANET_USE_HIP) && (defined(__GFX9__) || defined(__GFX8__))
}

// Maximum number of bytes that can be copied in a single instruction.
static constexpr __device__ int anet_cuda_get_max_cpy_bytes() {
#if defined(ANET_USE_HIP) || defined(ANET_USE_MUSA)
    return 16;
#else
#if __CUDA_ARCH__ >= ANET_CUDA_CC_VOLTA
    return 16;
#else
    return 8;
#endif // __CUDA_ARCH__ >= ANET_CUDA_CC_VOLTA
#endif // defined(ANET_USE_HIP) || defined(ANET_USE_MUSA)
}

static __device__ int no_device_code(
    const char * file_name, const int line, const char * function_name, const int arch, const char * arch_list) {

#if defined(ANET_USE_HIP)
    printf("%s:%d: ERROR: HIP kernel %s has no device code compatible with HIP arch %d.\n",
           file_name, line, function_name, arch);
    ANET_UNUSED(arch_list);
#else
    printf("%s:%d: ERROR: CUDA kernel %s has no device code compatible with CUDA arch %d. anet-cuda.cu was compiled for: %s\n",
           file_name, line, function_name, arch, arch_list);
#endif // defined(ANET_USE_HIP)
    __trap();

    ANET_UNUSED(no_device_code); // suppress unused function warning

    return 0;
}

#ifdef __CUDA_ARCH__
#define NO_DEVICE_CODE no_device_code(__FILE__, __LINE__, __FUNCTION__, __CUDA_ARCH__, STRINGIZE(__CUDA_ARCH_LIST__))
#else
#define NO_DEVICE_CODE //ANET_ABORT("NO_DEVICE_CODE not valid in host code.")
#endif // __CUDA_ARCH__
