#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmq-config.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

#include <climits>
#include <cstdint>

static void anet_cuda_mul_mat_q_switch_type(anet_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const anet_prec prec_src1) {
    switch (args.type_x) {
        case ANET_TYPE_Q1_0:
            mul_mat_q_case<ANET_TYPE_Q1_0, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_Q2_0:
            mul_mat_q_case<ANET_TYPE_Q2_0, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_Q4_0:
            mul_mat_q_case<ANET_TYPE_Q4_0, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_Q4_1:
            mul_mat_q_case<ANET_TYPE_Q4_1, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_Q5_0:
            mul_mat_q_case<ANET_TYPE_Q5_0, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_Q5_1:
            mul_mat_q_case<ANET_TYPE_Q5_1, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_Q8_0:
            mul_mat_q_case<ANET_TYPE_Q8_0, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_TQ1_0:
            mul_mat_q_case<ANET_TYPE_TQ1_0, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_TQ2_0:
            mul_mat_q_case<ANET_TYPE_TQ2_0, ANET_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case ANET_TYPE_Q2_K:
            mul_mat_q_case<ANET_TYPE_Q2_K, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_Q3_K:
            mul_mat_q_case<ANET_TYPE_Q3_K, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_Q4_K:
            mul_mat_q_case<ANET_TYPE_Q4_K, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_Q5_K:
            mul_mat_q_case<ANET_TYPE_Q5_K, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_Q6_K:
            mul_mat_q_case<ANET_TYPE_Q6_K, ANET_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case ANET_TYPE_IQ1_S:
            mul_mat_q_case<ANET_TYPE_IQ1_S, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ2_XXS:
            mul_mat_q_case<ANET_TYPE_IQ2_XXS, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ2_XS:
            mul_mat_q_case<ANET_TYPE_IQ2_XS, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ2_S:
            mul_mat_q_case<ANET_TYPE_IQ2_S, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ3_XXS:
            mul_mat_q_case<ANET_TYPE_IQ3_XXS, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ3_S:
            mul_mat_q_case<ANET_TYPE_IQ3_S, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ4_XS:
            mul_mat_q_case<ANET_TYPE_IQ4_XS, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_IQ4_NL:
            mul_mat_q_case<ANET_TYPE_IQ4_NL, ANET_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case ANET_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == ANET_PREC_Q4) {
                mul_mat_q_case<ANET_TYPE_MXFP4, ANET_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<ANET_TYPE_MXFP4, ANET_PREC_Q8>(ctx, args, stream);
            break;
        case ANET_TYPE_NVFP4:
            if (prec_src1 == ANET_PREC_Q4) {
                mul_mat_q_case<ANET_TYPE_NVFP4, ANET_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<ANET_TYPE_NVFP4, ANET_PREC_Q8>(ctx, args, stream);
            break;
        default:
            ANET_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static anet_prec anet_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("ANET_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return ANET_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return ANET_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return ANET_PREC_Q8;
    }
    if (env_cpp != "auto") {
        ANET_LOG_WARN("%s: Unknown value for ANET_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return ANET_PREC_UNDEFINED;
}

// ANET_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static anet_prec anet_cuda_mmq_get_prec(const anet_prec prec_requested) {
    static const anet_prec prec_env = anet_cuda_mmq_get_prec_env();
    return prec_env != ANET_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool anet_cuda_mmq_prec_src1_supported(const anet_prec prec_requested) {
    const anet_prec prec = anet_cuda_mmq_get_prec(prec_requested);
    return prec == ANET_PREC_UNDEFINED || prec == ANET_PREC_Q8 || prec == ANET_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
anet_prec anet_cuda_mmq_get_prec_src1(const anet_type type, const anet_prec prec_requested, const int cc) {
    ANET_ASSERT(anet_cuda_mmq_prec_src1_supported(prec_requested));
    const anet_prec prec = anet_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == ANET_TYPE_NVFP4 || type == ANET_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == ANET_PREC_Q8 || !can_use_q4) {
        return ANET_PREC_Q8;
    }
    return ANET_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int anet_cuda_mmq_get_J_best(
        const anet_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const anet_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const anet_cuda_mmq_config config = anet_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == ANET_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

void anet_cuda_mul_mat_q(
        anet_backend_cuda_context & ctx, const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * ids, anet_tensor * dst,
        const anet_cuda_mm_fusion_args_host * fusion) {
    ANET_ASSERT(        src1->type == ANET_TYPE_F32 || src1->type == ANET_TYPE_BF16);
    ANET_ASSERT(        dst->type  == ANET_TYPE_F32 || dst->type  == ANET_TYPE_BF16);
    ANET_ASSERT(!ids || ids->type  == ANET_TYPE_I32); // Optional, used for batched ANET_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const anet_tensor * gate = fusion ? fusion->gate : nullptr;
    anet_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        ANET_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const anet_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            ANET_ASSERT(!scale || (src0->type == ANET_TYPE_NVFP4 && scale->type == ANET_TYPE_F32 && anet_is_contiguous(scale) &&
                anet_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            ANET_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            ANET_ASSERT(gate->type == src0->type && anet_are_same_shape(gate, src0) && anet_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            ANET_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    ANET_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = anet_cuda_get_device();
    const int    cc    = anet_cuda_info().devices[id].cc;
    const size_t smpbo = anet_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = anet_type_size(src0->type);
    const size_t ts_src1 = anet_type_size(src1->type);
    const size_t ts_dst  = anet_type_size(dst->type);

    ANET_ASSERT(        nb00       == ts_src0);
    ANET_ASSERT(        nb10       == ts_src1);
    ANET_ASSERT(        nb0        == ts_dst);
    ANET_ASSERT(!ids || ids->nb[0] == anet_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const anet_tensor * t : { src0, gate }) {
        if (t && anet_backend_buffer_get_usage(t->buffer) == ANET_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = anet_nbytes(t);
            const size_t size_alloc = anet_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                ANET_ASSERT(anet_is_contiguously_allocated(t));
                ANET_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = ANET_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = anet_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const anet_prec prec_src1 = anet_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : anet_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == ANET_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    int nstages_best  = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (cc == ANET_CUDA_CC_BLACKWELL && !fallback && ncols_opt <= 16 &&
                    (src0->type == ANET_TYPE_Q4_K || src0->type == ANET_TYPE_Q5_K)) {
                ncols_opt = ncols_opt <= 8 ? 16 : 32;
            }
        }

        // MoE: try a 2-stage config first, with tiles wider than the mean tokens per expert.
        auto get_config_pipe = [&](const int J) {
            const anet_cuda_mmq_config config = anet_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1, 2);
            return config.type != ANET_TYPE_COUNT && (size_t) anet_cuda_mmq_kq_pipe_nbytes_shared(config) <= smpbo;
        };
        if (ids && !fallback && ne13 == 1 && ncols_opt >= ANET_CUDA_MMQ_KQ_PIPE_J_MIN && ncols_opt <= 128 &&
                get_config_pipe(ANET_PAD(ncols_opt, 8))) {
            for (int J = ANET_PAD(std::min<int64_t>(128, std::max(ncols_opt + 16, 3*ncols_opt/2)), 8); J >= 8; J -= 8) {
                if (!get_config_pipe(J)) {
                    continue;
                }
                const anet_cuda_mmq_config config = anet_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1, 2);
                if (anet_cuda_mmq_moe_pipe_ok(config, fusion_device.gate != nullptr, src0->data, fusion_device.gate,
                        ne01, ne00, ne12*ids->ne[0], ne02, anet_cuda_info().devices[id].nsm)) {
                    J_best        = J;
                    nthreads_best = config.nthreads;
                    nstages_best  = config.nstages;
                }
                break;
            }
        }
        if (nstages_best == 0) {
            J_best = anet_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
        }
    }
    ANET_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        anet_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
        anet_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == ANET_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = anet_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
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
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, dst_d, dst->type,
            src0->type == ANET_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
        anet_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    ANET_ASSERT(ne13 == 1);
    ANET_ASSERT(nb12 % nb11 == 0);
    ANET_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    ANET_ASSERT(ne1 == n_expert_used);

    anet_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    anet_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = anet_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);
    anet_cuda_pool_alloc<anet_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        ANET_ASSERT(ids->nb[0] == anet_element_size(ids));
        const int si1  = ids->nb[1] / anet_element_size(ids);
        const int sis1 = nb12 / nb11;

        anet_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    anet_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    anet_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == ANET_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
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
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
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
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d, dst->type,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device, nstages_best};

    anet_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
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
        case ANET_TYPE_TQ1_0:
        case ANET_TYPE_TQ2_0:
            // MMQ configs exist for NVIDIA only.
            mmq_supported = !ANET_CUDA_CC_IS_AMD(cc);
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

    // sm_80: MMQ saturates earlier than cuBLAS.
    if (cc == ANET_CUDA_CC_AMPERE && n_experts == 0) {
        switch (type) {
            case ANET_TYPE_IQ2_XS:
            case ANET_TYPE_IQ2_S:
            case ANET_TYPE_TQ1_0:
                return ne11 < 192;
            case ANET_TYPE_Q1_0:
                return ne11 < 512;
            case ANET_TYPE_Q2_0:
            case ANET_TYPE_Q4_0:
            case ANET_TYPE_Q4_1:
            case ANET_TYPE_Q5_0:
            case ANET_TYPE_Q5_1:
            case ANET_TYPE_Q3_K:
            case ANET_TYPE_Q4_K:
            case ANET_TYPE_IQ1_S:
            case ANET_TYPE_IQ4_XS:
            case ANET_TYPE_IQ4_NL:
            case ANET_TYPE_TQ2_0:
                return ne11 < 384;
            default:
                return ne11 < 256;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (anet_cuda_highest_compiled_arch(cc) < ANET_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= ANET_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef ANET_CUDA_FORCE_MMQ
    return true;
#endif //ANET_CUDA_FORCE_MMQ

    if (ANET_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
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
        if (ne11 <= 256 && (type == ANET_TYPE_Q2_K || type == ANET_TYPE_Q3_K || type == ANET_TYPE_Q4_K || type == ANET_TYPE_Q5_K || type == ANET_TYPE_IQ2_XS || type == ANET_TYPE_IQ2_S)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (ANET_CUDA_CC_IS_RDNA3(cc) || ANET_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case ANET_TYPE_Q6_K:
                    return ne11 <= (ANET_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case ANET_TYPE_IQ2_XS:
                case ANET_TYPE_IQ2_S:
                    return ANET_CUDA_CC_IS_RDNA3_5(cc) || ANET_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == ANET_CUDA_CC_VEGA || ANET_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == ANET_CUDA_CC_PH1) {
        return false;
    }

    return (!ANET_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool anet_cuda_mmq_fusion_is_efficient(
        const anet_type type, const anet_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = anet_cuda_info().devices[device].cc;
    const int    nsm   = anet_cuda_info().devices[device].nsm;
    const size_t smpbo = anet_cuda_info().devices[device].smpbo;

    // Same tile width as anet_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const anet_prec prec_src1 = anet_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = anet_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = anet_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
