#pragma once

#include "common-context.cuh"

struct anet_cuda_mm_fusion_args_host {
    const anet_tensor * x_bias = nullptr; // F32, or BF16 for a BF16 result in MMVQ and MMVF without ids (e.g. the residual)
    const anet_tensor * gate = nullptr;
    const anet_tensor * gate_bias = nullptr;
    const anet_tensor * x_scale = nullptr;
    const anet_tensor * gate_scale = nullptr;
    anet_glu_op glu_op;
    float glu_limit = 0.0f;
    anet_prec prec_src1 = ANET_PREC_UNDEFINED; // src1 precision requested by the fused MUL_MATs (MMQ)
    const anet_tensor * shared_up = nullptr;
    const anet_tensor * shared_gate = nullptr;
    anet_tensor * shared_dst = nullptr;
};

struct anet_cuda_mm_fusion_args_device {
    const void * x_bias = nullptr;
    const void * gate = nullptr;
    const void * gate_bias = nullptr;
    const void * x_scale = nullptr;
    const void * gate_scale = nullptr;
    anet_glu_op glu_op;
    float glu_limit = 0.0f;
    const void * shared_up = nullptr;
    const void * shared_gate = nullptr;
    void * shared_dst = nullptr; // of the type of dst
    uint32_t shared_stride_col_dst = 0;
    anet_type x_bias_type = ANET_TYPE_F32;
};

void anet_cuda_op_mul_mat(anet_backend_cuda_context & ctx, anet_tensor * dst);
bool anet_cuda_mul_mat_id_needs_sync(const anet_tensor * dst, int cc);

void anet_cuda_mul_mat_f(anet_backend_cuda_context & ctx, const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * ids, anet_tensor * dst);

bool anet_cuda_should_use_mmf(enum anet_type type, int cc, int warp_size, const int64_t * scr0_ne, const size_t * src0_nb, const int src1_ncols, bool mul_mat_id);

static constexpr __host__ bool anet_cuda_mmq_needs_fallback(const int64_t nrows_x) {
    return nrows_x % 128 != 0;
}

// Weight types with a fused gate/up/GLU path (see anet_cuda_mmq_get_util_funcs).
static constexpr __host__ __device__ bool anet_cuda_mmq_fusion_supported(const anet_type type) {
    return type == ANET_TYPE_Q4_K || type == ANET_TYPE_Q5_K || type == ANET_TYPE_Q6_K || type == ANET_TYPE_Q8_0 || type == ANET_TYPE_IQ4_XS ||
        type == ANET_TYPE_NVFP4;
}

void anet_cuda_mul_mat_q(
        anet_backend_cuda_context & ctx, const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * ids, anet_tensor * dst,
        const anet_cuda_mm_fusion_args_host * fusion = nullptr);

bool anet_cuda_should_use_mmq(enum anet_type type, int cc, int64_t ne11, int64_t n_experts);

// The src1 precision of MMQ: ANET_PREC_Q4 for MXFP4 and NVFP4 on Blackwell unless the precision is ANET_PREC_Q8, else ANET_PREC_Q8.
// ANET_CUDA_MMQ_PREC, if set, replaces prec_requested. prec_requested must pass anet_cuda_mmq_prec_src1_supported (asserted).
anet_prec anet_cuda_mmq_get_prec_src1(anet_type type, anet_prec prec_requested, int cc);

// Whether MMQ takes this src1 precision request: UNDEFINED, Q8 or Q4 after the ANET_CUDA_MMQ_PREC override.
bool anet_cuda_mmq_prec_src1_supported(anet_prec prec_requested);

// prec_requested: the src1 precision requested by the fused MUL_MATs.
bool anet_cuda_mmq_fusion_is_efficient(anet_type type, anet_prec prec_requested, int64_t nrows_x, int64_t ncols, int64_t nchannels, int device);
