#include "common-context.cuh"
#include "anet.h"

#include <initializer_list>

// Rows that one CUDA block handles.
#define TOPK_MOE_ROWS_PER_BLOCK 8

struct anet_cuda_topk_moe_args {
    bool sigmoid{};
    bool sqrt_softplus{};
    bool softmax{};
    bool delayed_softmax{};
    bool prob_bias{};
    bool norm{};
    bool norm_bias{};    // the weight sum gets SCALE (sum + bias) instead of CLAMP
    bool scale{};
    int  n_groups{};     // > 0: pick experts only from the top n_group_used expert groups
    int  n_group_used{};
};

void anet_cuda_op_topk_moe(anet_backend_cuda_context &     ctx,
                           const anet_tensor *             logits,
                           anet_tensor *                   weights,
                           anet_tensor *                   ids,
                           const anet_tensor *             denom,
                           const anet_tensor *             scale,
                           const anet_tensor *             bias,
                           const anet_cuda_topk_moe_args & args);

bool anet_cuda_should_use_topk_moe(const anet_tensor * gating_op,
                                   const anet_tensor * weights,
                                   const anet_tensor * logits,
                                   const anet_tensor * ids);
