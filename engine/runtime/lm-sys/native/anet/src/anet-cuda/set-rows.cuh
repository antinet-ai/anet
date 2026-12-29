#pragma once

#include "common-context.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void anet_cuda_op_set_rows(anet_backend_cuda_context & ctx, anet_tensor * dst);
