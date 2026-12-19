#include "common.cuh"
#include "anet.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct anet_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)
};

void anet_cuda_op_gated_delta_net(anet_backend_cuda_context & ctx, anet_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see anet_cuda_try_gdn_cache_fusion)
void anet_cuda_op_gated_delta_net_fused_cache(anet_backend_cuda_context & ctx, anet_tensor * dst,
                                              anet_cuda_gated_delta_net_fused_cache cache);
