#include "common-context.cuh"

#if defined(ANET_USE_HIP) || defined(ANET_USE_MUSA)
ANET_NORETURN
#endif
void anet_cuda_op_sleep(anet_backend_cuda_context & ctx, anet_tensor * dst);
