#include "common-context.cuh"

bool anet_cuda_op_mul_mat_use_fwht(const struct anet_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
bool anet_cuda_op_fwht(anet_backend_cuda_context & ctx, const anet_tensor * src, anet_tensor * dst);
