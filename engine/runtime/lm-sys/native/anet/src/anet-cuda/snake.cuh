#include "common-context.cuh"

// Fusion entry point. Caller supplies x/a/inv_b explicitly.
void anet_cuda_op_snake_fused(anet_backend_cuda_context & ctx,
                              const anet_tensor * x,
                              const anet_tensor * a,
                              const anet_tensor * inv_b,
                              anet_tensor *       dst);
