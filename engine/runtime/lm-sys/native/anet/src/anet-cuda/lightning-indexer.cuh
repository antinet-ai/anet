#include "common-context.cuh"

void anet_cuda_lightning_indexer(anet_backend_cuda_context & ctx, anet_tensor * dst);
bool anet_cuda_lightning_indexer_supported(int device, const anet_tensor * dst);
