#include "common.cuh"

// Returns whether the Fast Walsh-Hadamard transform could be used.
bool anet_cuda_op_fwht(anet_backend_cuda_context & ctx, const anet_tensor * src, anet_tensor * dst);
