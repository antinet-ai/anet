#include "common-context.cuh"

#define CUDA_WKV_BLOCK_SIZE 64

void anet_cuda_op_rwkv_wkv6(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_rwkv_wkv7(anet_backend_cuda_context & ctx, anet_tensor * dst);
