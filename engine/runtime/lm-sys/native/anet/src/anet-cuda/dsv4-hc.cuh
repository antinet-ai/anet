#include "common.cuh"
#include "anet.h"

void anet_cuda_op_dsv4_hc_comb(anet_backend_cuda_context & ctx, anet_tensor * dst);
void anet_cuda_op_dsv4_hc_pre(anet_backend_cuda_context & ctx, anet_tensor * dst);
void anet_cuda_op_dsv4_hc_post(anet_backend_cuda_context & ctx, anet_tensor * dst);
