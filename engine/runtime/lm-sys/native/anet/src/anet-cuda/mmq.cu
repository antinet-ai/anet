#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

#include <cstdint>

static void anet_cuda_mul_mat_q_switch_type(anet_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.type_x) {
        case ANET_TYPE_Q1_0:
            mul_mat_q_case<ANET_TYPE_Q1_0>(ctx, args, stream);
            break;
        case ANET_TYPE_Q2_0:
            mul_mat_q_case<ANET_TYPE_Q2_0>(ctx, args, stream);
            break;
        case ANET_TYPE_Q4_0:
            mul_mat_q_case<ANET_TYPE_Q4_0>(ctx, args, stream);
            break;
        case ANET_TYPE_Q4_1:
            mul_mat_q_case<ANET_TYPE_Q4_1>(ctx, args, stream);
            break;
        case ANET_TYPE_Q5_0:
            mul_mat_q_case<ANET_TYPE_Q5_0>(ctx, args, stream);
            break;
        case ANET_TYPE_Q5_1:
            mul_mat_q_case<ANET_TYPE_Q5_1>(ctx, args, stream);
            break;
        case ANET_TYPE_Q8_0:
            mul_mat_q_case<ANET_TYPE_Q8_0>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case ANET_TYPE_Q2_K:
            mul_mat_q_case<ANET_TYPE_Q2_K>(ctx, args, stream);
            break;
        case ANET_TYPE_Q3_K:
            mul_mat_q_case<ANET_TYPE_Q3_K>(ctx, args, stream);
            break;
        case ANET_TYPE_Q4_K:
            mul_mat_q_case<ANET_TYPE_Q4_K>(ctx, args, stream);
            break;
        case ANET_TYPE_Q5_K:
            mul_mat_q_case<ANET_TYPE_Q5_K>(ctx, args, stream);
            break;
        case ANET_TYPE_Q6_K:
            mul_mat_q_case<ANET_TYPE_Q6_K>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case ANET_TYPE_IQ1_S:
            mul_mat_q_case<ANET_TYPE_IQ1_S>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ2_XXS:
            mul_mat_q_case<ANET_TYPE_IQ2_XXS>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ2_XS:
            mul_mat_q_case<ANET_TYPE_IQ2_XS>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ2_S:
            mul_mat_q_case<ANET_TYPE_IQ2_S>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ3_XXS:
            mul_mat_q_case<ANET_TYPE_IQ3_XXS>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ3_S:
            mul_mat_q_case<ANET_TYPE_IQ3_S>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ4_XS:
            mul_mat_q_case<ANET_TYPE_IQ4_XS>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ4_NL:
            mul_mat_q_case<ANET_TYPE_IQ4_NL>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case ANET_TYPE_MXFP4:
            mul_mat_q_case<ANET_TYPE_MXFP4>(ctx, args, stream);
            break;
        case ANET_TYPE_NVFP4:
            mul_mat_q_case<ANET_TYPE_NVFP4>(ctx, args, stream);
            break;
        default:
            ANET_ABORT("fatal error");
            break;
    }
}

void anet_cuda_mul_mat_q(
        anet_backend_cuda_context & ctx, const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * ids, anet_tensor * dst) {
    ANET_ASSERT(        src1->type == ANET_TYPE_F32);
    ANET_ASSERT(        dst->type  == ANET_TYPE_F32);
    ANET_ASSERT(!ids || ids->type  == ANET_TYPE_I32); // Optional, used for batched ANET_MUL_MAT_ID.

    ANET_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    const int cc = anet_cuda_info().devices[anet_cuda_get_device()].cc;

    const size_t ts_src0 = anet_type_size(src0->type);
    const size_t ts_src1 = anet_type_size(src1->type);
    const size_t ts_dst  = anet_type_size(dst->type);

    ANET_ASSERT(        nb00       == ts_src0);
    ANET_ASSERT(        nb10       == ts_src1);
    ANET_ASSERT(        nb0        == ts_dst);
    ANET_ASSERT(!ids || ids->nb[0] == anet_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (anet_backend_buffer_get_usage(src0->buffer) == ANET_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = anet_nbytes(src0);
        const size_t size_alloc = anet_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            ANET_ASSERT(anet_is_contiguously_allocated(src0));
            ANET_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = ANET_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ne01 % 128 != 0;

    const bool use_native_fp4 = blackwell_mma_available(cc) && (src0->type == ANET_TYPE_MXFP4 || src0->type == ANET_TYPE_NVFP4);
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    if (!ids) {
        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block +
            anet_cuda_mmq_get_J_max(src0->type, fallback, cc, ne11) * sizeof(block_q8_1_mmq);
        anet_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
        anet_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == ANET_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11);
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = anet_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1_d, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1_d, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, dst_d,
            src0->type == ANET_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ne1};
        anet_cuda_mul_mat_q_switch_type(ctx, args, stream);
        return;
    }

    ANET_ASSERT(ne13 == 1);
    ANET_ASSERT(nb12 % nb11 == 0);
    ANET_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    ANET_ASSERT(ne1 == n_expert_used);

    anet_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    anet_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows);
    anet_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), ne02 + 1);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        ANET_ASSERT(ids->nb[0] == anet_element_size(ids));
        const int si1  = ids->nb[1] / anet_element_size(ids);
        const int sis1 = nb12 / nb11;

        anet_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            ne02, ne12, n_expert_used, ne11, si1, sis1, /*write_inverse =*/ dedup_bcast, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block +
        anet_cuda_mmq_get_J_max(src0->type, fallback, cc, ne11) * sizeof(block_q8_1_mmq);
    anet_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    anet_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == ANET_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used);
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = anet_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), expert_bounds.get(), dst_d,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02, ne02, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ne12};

    anet_cuda_mul_mat_q_switch_type(ctx, args, stream);
}

bool anet_cuda_should_use_mmq(enum anet_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef ANET_CUDA_FORCE_CUBLAS
    return false;
#endif // ANET_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case ANET_TYPE_Q1_0:
        case ANET_TYPE_Q2_0:
        case ANET_TYPE_Q4_0:
        case ANET_TYPE_Q4_1:
        case ANET_TYPE_Q5_0:
        case ANET_TYPE_Q5_1:
        case ANET_TYPE_Q8_0:
// -------------------------------------------------
        case ANET_TYPE_Q2_K:
        case ANET_TYPE_Q3_K:
        case ANET_TYPE_Q4_K:
        case ANET_TYPE_Q5_K:
        case ANET_TYPE_Q6_K:
// -------------------------------------------------
        case ANET_TYPE_IQ1_S:
        case ANET_TYPE_IQ2_XXS:
        case ANET_TYPE_IQ2_XS:
        case ANET_TYPE_IQ2_S:
        case ANET_TYPE_IQ3_XXS:
        case ANET_TYPE_IQ3_S:
        case ANET_TYPE_IQ4_XS:
        case ANET_TYPE_IQ4_NL:
// -------------------------------------------------
        case ANET_TYPE_MXFP4:
        case ANET_TYPE_NVFP4:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = anet_cuda_get_device();
        const size_t smpbo = anet_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (anet_cuda_highest_compiled_arch(cc) < ANET_CUDA_CC_DP4A) {
        return false;
    }

#ifdef ANET_CUDA_FORCE_MMQ
    return true;
#endif //ANET_CUDA_FORCE_MMQ

    if (ANET_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (ANET_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == ANET_TYPE_Q4_0 || type == ANET_TYPE_Q4_1 || type == ANET_TYPE_Q5_0 || type == ANET_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == ANET_TYPE_Q4_K || type == ANET_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (ANET_CUDA_CC_IS_RDNA3(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case ANET_TYPE_Q2_K:
                    return ne11 <= 128;
                case ANET_TYPE_Q6_K:
                    return ne11 <= (ANET_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case ANET_TYPE_IQ2_XS:
                case ANET_TYPE_IQ2_S:
                    return ANET_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        return true;
    }

    // gfx900 (Vega 10) lacks native dp4a, loses to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == ANET_CUDA_CC_VEGA) {
        return n_experts > 0;
    }

    return (!ANET_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}
