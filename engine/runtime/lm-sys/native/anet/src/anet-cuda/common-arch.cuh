#pragma once

#include "common.cuh"

#ifdef __CUDA_ARCH_LIST__
constexpr bool anet_cuda_has_arch_impl(int) {
    return false;
}

template<class ... Archs>
constexpr bool anet_cuda_has_arch_impl(const int arch, const int first, Archs... rest) {
    return arch == first || anet_cuda_has_arch_impl(arch, rest...);
}

constexpr bool anet_cuda_has_arch(const int arch) {
    return anet_cuda_has_arch_impl(arch, __CUDA_ARCH_LIST__);
}

constexpr int anet_cuda_highest_compiled_arch_impl(const int /*arch*/, const int cur) {
    if (cur == 0) {
        return -1;
    }
    return cur;
}

template<class ... Archs>
constexpr int anet_cuda_highest_compiled_arch_impl(const int arch, const int cur, const int first, Archs... rest) {
    if (first <= arch && first > cur) {
        return anet_cuda_highest_compiled_arch_impl(arch, first, rest...);
    } else {
        return anet_cuda_highest_compiled_arch_impl(arch, cur, rest...);
    }
}

constexpr int anet_cuda_highest_compiled_arch(const int arch) {
    return anet_cuda_highest_compiled_arch_impl(arch, 0, __CUDA_ARCH_LIST__);
}
#else
static constexpr int anet_cuda_highest_compiled_arch(const int arch) {
    return arch;
}
#endif // __CUDA_ARCH_LIST__

static bool fp16_available(const int cc) {
    return anet_cuda_highest_compiled_arch(cc) >= ANET_CUDA_CC_PASCAL ||
        (ANET_CUDA_CC_IS_MTHREADS(cc) && cc >= ANET_CUDA_CC_PH1);
}

static bool fast_fp16_available(const int cc) {
    return ANET_CUDA_CC_IS_AMD(cc) ||
        (ANET_CUDA_CC_IS_NVIDIA(cc) && fp16_available(cc) && anet_cuda_highest_compiled_arch(cc) != 610) ||
        (ANET_CUDA_CC_IS_MTHREADS(cc) && fp16_available(cc));
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fast_fp16_hardware_available(const int cc) {
    return (ANET_CUDA_CC_IS_NVIDIA(cc) && cc >= ANET_CUDA_CC_PASCAL && cc != 610) || ANET_CUDA_CC_IS_AMD(cc) ||
        (ANET_CUDA_CC_IS_MTHREADS(cc) && cc >= ANET_CUDA_CC_QY2);
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fp16_mma_hardware_available(const int cc) {
    return (ANET_CUDA_CC_IS_NVIDIA(cc) && cc >= ANET_CUDA_CC_VOLTA) ||
        ANET_CUDA_CC_IS_CDNA(cc) || ANET_CUDA_CC_IS_RDNA3(cc) || ANET_CUDA_CC_IS_RDNA4_M(cc) || ANET_CUDA_CC_IS_RDNA4(cc) ||
        (ANET_CUDA_CC_IS_MTHREADS(cc) && cc >= ANET_CUDA_CC_QY2);
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fast_bf16_hardware_available(const int cc) {
        return (ANET_CUDA_CC_IS_AMD(cc) && (cc >= ANET_CUDA_CC_RDNA3 || ANET_CUDA_CC_IS_CDNA(cc)))
            || (ANET_CUDA_CC_IS_NVIDIA(cc) && cc >= ANET_CUDA_CC_AMPERE);
}

static bool bf16_mma_hardware_available(const int cc) {
    return (ANET_CUDA_CC_IS_NVIDIA(cc) && cc >= ANET_CUDA_CC_AMPERE) ||
        ANET_CUDA_CC_IS_CDNA(cc) || cc >= ANET_CUDA_CC_RDNA3 ||
        (ANET_CUDA_CC_IS_MTHREADS(cc) && cc >= ANET_CUDA_CC_PH1);
}

static bool fp32_mma_hardware_available(const int cc) {
    return ANET_CUDA_CC_IS_CDNA(cc);
}

static bool amd_mfma_available(const int cc) {
    return ANET_CUDA_CC_IS_CDNA(cc);
}

static bool amd_wmma_available(const int cc) {
    return ANET_CUDA_CC_IS_RDNA3(cc) || ANET_CUDA_CC_IS_RDNA4_M(cc) || ANET_CUDA_CC_IS_RDNA4(cc);
}

static bool volta_mma_available(const int cc) {
    return ANET_CUDA_CC_IS_NVIDIA(cc) && anet_cuda_highest_compiled_arch(cc) == ANET_CUDA_CC_VOLTA;
}

static bool turing_mma_available(const int cc) {
    return ANET_CUDA_CC_IS_NVIDIA(cc) && anet_cuda_highest_compiled_arch(cc) >= ANET_CUDA_CC_TURING;
}

static bool ampere_mma_available(const int cc) {
    return ANET_CUDA_CC_IS_NVIDIA(cc) && anet_cuda_highest_compiled_arch(cc) >= ANET_CUDA_CC_AMPERE;
}

static bool cp_async_available(const int cc) {
    return ANET_CUDA_CC_IS_NVIDIA(cc) && anet_cuda_highest_compiled_arch(cc) >= ANET_CUDA_CC_AMPERE;
}

static constexpr bool blackwell_mma_available(const int cc) {
    return ANET_CUDA_CC_IS_NVIDIA(cc) && anet_cuda_highest_compiled_arch(cc) >= ANET_CUDA_CC_BLACKWELL &&
           anet_cuda_highest_compiled_arch(cc) < ANET_CUDA_CC_RUBIN;
}

static bool fp8_mma_hardware_available(const int cc) {
    return ANET_CUDA_CC_IS_NVIDIA(cc) && cc >= ANET_CUDA_CC_ADA_LOVELACE && cc < ANET_CUDA_CC_RUBIN;
}
