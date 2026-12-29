#include "common-context.cuh"

void anet_cuda_flash_attn_ext(anet_backend_cuda_context & ctx, anet_tensor * dst);

bool anet_cuda_flash_attn_ext_supported(int device, const anet_tensor * dst);

size_t anet_cuda_flash_attn_ext_get_alloc_size(int device, const anet_tensor * dst);
