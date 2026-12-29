#include "common-context.cuh"

void anet_cuda_op_moe_weighted_reduction(anet_backend_cuda_context & ctx,
                                         const anet_tensor *         experts,
                                         const anet_tensor *         expert_scale,
                                         const anet_tensor *         weights,
                                         anet_tensor *               dst);
