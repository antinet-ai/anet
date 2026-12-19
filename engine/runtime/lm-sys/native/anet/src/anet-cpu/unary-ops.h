#pragma once

#include "common.h"

#ifdef __cplusplus
extern "C" {
#endif

void anet_compute_forward_abs(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_sgn(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_neg(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_step(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_tanh(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_elu(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_relu(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_sigmoid(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_hardsigmoid(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_exp(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_hardswish(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_sqr(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_sqrt(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_sin(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_cos(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_log(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_expm1(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_softplus(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_floor(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_ceil(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_round(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_trunc(const struct anet_compute_params * params, struct anet_tensor * dst);
void anet_compute_forward_xielu(const struct anet_compute_params * params, struct anet_tensor * dst);

#ifdef __cplusplus
}
#endif
