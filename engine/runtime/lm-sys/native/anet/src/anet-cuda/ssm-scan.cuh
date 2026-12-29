#include "common-context.cuh"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always the state row size, set in-kernel)
struct anet_cuda_ssm_scan_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots
};

void anet_cuda_op_ssm_scan(anet_backend_cuda_context & ctx, anet_tensor * dst);

// same op, but writes the state snapshot(s) into the cache instead of dst (see anet_cuda_try_ssm_scan_cache_fusion)
void anet_cuda_op_ssm_scan_fused_cache(anet_backend_cuda_context & ctx, anet_tensor * dst,
                                       anet_cuda_ssm_scan_fused_cache cache);
