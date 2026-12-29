#pragma once

#include "common-context.cuh"

// fused op chains of the Inkling 2 graph
int anet_cuda_try_fuse_inkling2(anet_backend_cuda_context * cuda_ctx, anet_cgraph * cgraph, int i);

struct anet_cuda_depth_mix_match {
    const anet_tensor * stack    = nullptr;
    const anet_tensor * cur      = nullptr;
    const anet_tensor * query    = nullptr;
    anet_tensor *       dst      = nullptr;
    bool                norm_cur = false;
    float               eps      = 0.0f;
    float               scale    = 0.0f;
};

// node count of the depth mix at node i that the fused kernel can run, or 0; the caller does the memory range check
int anet_cuda_match_depth_mix(const anet_cgraph * cgraph, int i, anet_cuda_depth_mix_match & match);

// largest conv width and stack depth the fused kernels handle
#define ANET_CUDA_SHORT_CONV_MAX_K   8
#define ANET_CUDA_DEPTH_MIX_MAX_ROWS 16

// the most tokens the fused loop controller handles, larger batches use the matrix multiplications
#define ANET_CUDA_LOOP_CTRL_MAX_TOKENS 8

// the longest relative-position vector the fused bias kernel handles, Inkling 2's n_relative
#define ANET_CUDA_REL_BIAS_MAX_K 16

// situ(g, u) = (s1*tanh(s0*g + b0) + b1)*sigmoid(g)*(s3*tanh(s2*u + b2) + b3), with s and b of the four SCALE nodes
void anet_cuda_op_situ(anet_backend_cuda_context & ctx, const anet_tensor * gate, const anet_tensor * up,
        const float * s, const float * b, anet_tensor * dst);

// causal short conv: x = [past; cur^T], y = conv(x, w) (+ input-dependent taps per head), dst = s*(cur + y) + b (+ res)
// the K - 1 columns of x that end at token Ts - 1 - slot are the conv state of slot, for the last kw slots (kw = 1 without rollback)
// each thread does `run` tokens of a sequence in order, run == Ts lets dst be cur
struct anet_cuda_short_conv_args {
    const float * past;    // [K - 1, C, S], strides in elements
    int64_t       past_s1;
    int64_t       past_s2;
    const float * cur;     // [C, Ts*S], contiguous
    const float * w;       // [K, C], contiguous
    const float * dyn;     // [K*H, Ts*S] taps or nullptr
    int64_t       dyn_s1;
    int           n_heads;
    const float * res;     // [C, Ts*S], contiguous, or nullptr
    float       * dst;     // [C, Ts*S], contiguous
    float       * state;    // [K - 1, slot, C, S], strides in elements
    int64_t       state_slot_s;
    int64_t       state_ch_s;
    int64_t       state_seq_s;
    int           kw;
    int           run;
    int           C;
    int           K;
    int           Ts;
    int           S;
    float         scale;
    float         bias;
};

void anet_cuda_op_short_conv(anet_backend_cuda_context & ctx, const anet_cuda_short_conv_args & args);

// depth mix: states = [stack; rms_norm(cur)], p = softmax(scale*(states . query)), dst = p . states, written as [n, Q, T]
// norm_cur false: cur is already normalized
void anet_cuda_op_depth_mix(anet_backend_cuda_context & ctx, const anet_tensor * stack, const anet_tensor * cur,
        bool norm_cur, float eps, const anet_tensor * query, float scale, anet_tensor * dst);

// loop controller: gate = w_down . [rms_norm(cur); rms_norm(msg)], dst = cur - tanh(w_forget . gate)*cur + tanh(w_gain . gate)*msg
void anet_cuda_op_loop_ctrl(anet_backend_cuda_context & ctx, const anet_tensor * cur, const anet_tensor * msg, float eps,
        const anet_tensor * w_down, const anet_tensor * w_gain, const anet_tensor * w_forget, anet_tensor * gate, anet_tensor * dst);

// relative-position bias: dst[j, c] = w[:, j] . r[:, c] - s[c] for the rows j of w, -s[c] for the zero rows padded after them
void anet_cuda_op_rel_bias(anet_backend_cuda_context & ctx, const anet_tensor * w, const anet_tensor * r, const anet_tensor * s,
        anet_tensor * dst);
