#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool anet_cuda_should_use_mmq_few(const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * ids, const anet_tensor * dst, int cc);

// fusion: only the scalar weight scale of an NVFP4 or F8_E4M3 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void anet_cuda_mul_mat_q_few(anet_backend_cuda_context & ctx, const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * ids, anet_tensor * dst,
        const anet_cuda_mm_fusion_args_host * fusion = nullptr);
