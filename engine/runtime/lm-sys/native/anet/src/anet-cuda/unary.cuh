#pragma once
#include "common-context.cuh"

#define CUDA_NEG_BLOCK_SIZE 256
#define CUDA_STEP_BLOCK_SIZE 256
#define CUDA_GELU_BLOCK_SIZE 256
#define CUDA_SILU_BLOCK_SIZE 256
#define CUDA_SILU_BACK_BLOCK_SIZE 256
#define CUDA_TANH_BLOCK_SIZE 256
#define CUDA_RELU_BLOCK_SIZE 256
#define CUDA_SIGMOID_BLOCK_SIZE 256
#define CUDA_HARDSIGMOID_BLOCK_SIZE 256
#define CUDA_EXP_BLOCK_SIZE 256
#define CUDA_HARDSWISH_BLOCK_SIZE 256
#define CUDA_SQR_BLOCK_SIZE 256
#define CUDA_SQRT_BLOCK_SIZE 256
#define CUDA_SIN_BLOCK_SIZE 256
#define CUDA_COS_BLOCK_SIZE 256
#define CUDA_GLU_BLOCK_SIZE 256
#define CUDA_XIELU_BLOCK_SIZE 256

void anet_cuda_op_abs(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_sgn(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_neg(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_step(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_gelu(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_silu(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_silu_back(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_gelu_erf(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_gelu_quick(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_tanh(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_relu(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_sigmoid(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_hardsigmoid(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_exp(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_hardswish(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_leaky_relu(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_sqr(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_sqrt(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_sin(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_cos(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_log(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_expm1(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_softplus(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_elu(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_floor(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_ceil(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_round(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_trunc(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_reglu(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_geglu(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_swiglu(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_swiglu_oai(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_swiglu_clamp(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_geglu_erf(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_geglu_quick(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_xielu(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_unary_mul(anet_backend_cuda_context & ctx, anet_tensor * unary_node, anet_tensor * mul_node);

void anet_cuda_op_relu_sqr(anet_backend_cuda_context & ctx, anet_tensor * relu_node, anet_tensor * sqr_node);

__device__ __forceinline__ float anet_cuda_op_silu_single(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float anet_cuda_op_gelu_single(float x) {
    const float GELU_COEF_A    = 0.044715f;
    const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;

    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x)));
}

__device__ __forceinline__ float anet_cuda_op_swiglu_oai_single(float x, float g, float alpha = 1.702f, float limit = 7.0f) {
    x = fminf(x, limit);
    g = fmaxf(fminf(g, limit), -limit);

    float out_glu = x / (1.0f + expf(-x * alpha));
    out_glu = out_glu * (1.0f + g);
    return out_glu;
}

__device__ __forceinline__ float anet_cuda_op_swiglu_clamp_single(float gate, float up, float limit) {
    gate = fminf(gate, limit);
    up = fmaxf(fminf(up, limit), -limit);

    return anet_cuda_op_silu_single(gate) * up;
}

__device__ __forceinline__ float anet_cuda_op_glu_single(anet_glu_op op, float gate, float up, float limit) {
    switch (op) {
        case ANET_GLU_OP_SWIGLU:
            return up * anet_cuda_op_silu_single(gate);
        case ANET_GLU_OP_GEGLU:
            return up * anet_cuda_op_gelu_single(gate);
        case ANET_GLU_OP_SWIGLU_OAI:
            return anet_cuda_op_swiglu_oai_single(gate, up);
        case ANET_GLU_OP_SWIGLU_CLAMP:
            return anet_cuda_op_swiglu_clamp_single(gate, up, limit);
        default:
            return up * gate;
    }
}
