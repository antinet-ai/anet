#include "common-context.cuh"
#include "anet.h"

void anet_cuda_op_dsv4_hc_comb(anet_backend_cuda_context & ctx, anet_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void anet_cuda_op_dsv4_hc_pre(anet_backend_cuda_context & ctx, anet_tensor * dst, const anet_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void anet_cuda_op_dsv4_hc_post(anet_backend_cuda_context & ctx, anet_tensor * dst,
        const anet_tensor * gate_scale_in = nullptr, const anet_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void anet_cuda_op_dsv4_hc_weights(anet_backend_cuda_context & ctx, const anet_tensor * x, const anet_tensor * scale_in,
        const anet_tensor * base, anet_tensor * dst);
