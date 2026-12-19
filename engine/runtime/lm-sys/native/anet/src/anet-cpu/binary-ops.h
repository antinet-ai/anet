#pragma once

#include "common.h"

#ifdef __cplusplus
extern "C" {
#endif

void anet_compute_forward_add_non_quantized(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_sub(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_mul(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_div(const struct anet_compute_params * params, struct anet_tensor * dst);

#ifdef __cplusplus
}
#endif
