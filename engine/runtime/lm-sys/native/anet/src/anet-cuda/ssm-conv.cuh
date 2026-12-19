#include "common.cuh"

void anet_cuda_op_ssm_conv(anet_backend_cuda_context & ctx, anet_tensor * dst, anet_tensor * bias_add_node = nullptr, anet_tensor * silu_dst = nullptr);
