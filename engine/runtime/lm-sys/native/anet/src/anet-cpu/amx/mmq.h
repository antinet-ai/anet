#pragma once
#include "common.h"

size_t anet_backend_amx_desired_wsize(const struct anet_tensor * dst);

size_t anet_backend_amx_get_alloc_size(const struct anet_tensor * tensor);

void anet_backend_amx_convert_weight(struct anet_tensor * tensor, const void * data, size_t offset, size_t size);

void anet_backend_amx_mul_mat(const struct anet_compute_params * params, struct anet_tensor * dst);
