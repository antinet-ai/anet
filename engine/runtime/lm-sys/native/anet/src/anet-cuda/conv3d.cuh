#ifndef ANET_CUDA_CONV3D_CUH
#define ANET_CUDA_CONV3D_CUH

#include "common-context.cuh"

void anet_cuda_op_conv3d(anet_backend_cuda_context & ctx, anet_tensor * dst);

#endif
