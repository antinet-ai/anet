#pragma once

#include "anet-backend.h"

bool anet_cuda_get_tensor_n(int device,
        const anet_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);

bool anet_cuda_set_tensor_n(int device,
        anet_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);
