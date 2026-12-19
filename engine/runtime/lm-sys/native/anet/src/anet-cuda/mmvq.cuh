#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool anet_cuda_should_use_mmvq(enum anet_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(anet_type type, int cc);

void anet_cuda_mul_mat_vec_q(anet_backend_cuda_context & ctx,
    const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * ids, anet_tensor * dst, const anet_cuda_mm_fusion_args_host * fusion = nullptr);

void anet_cuda_op_mul_mat_vec_q(
    anet_backend_cuda_context & ctx,
    const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
