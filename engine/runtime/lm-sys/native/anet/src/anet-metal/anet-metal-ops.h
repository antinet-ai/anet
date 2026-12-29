#pragma once

#include "anet-metal-device.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct anet_metal_op * anet_metal_op_t;

struct anet_metal_fusion; // forward decl (anet-metal-device.h)

anet_metal_op_t anet_metal_op_init(
        anet_metal_device_t dev,
        anet_metal_cmd_buf_t cmd_buf,
        struct anet_cgraph * gf,
        struct anet_metal_fusion_info * finfo,
        int  idx_start,
        int  idx_end,
        bool use_concurrency,
        bool use_capture,
        int  debug_graph);

void anet_metal_op_free(anet_metal_op_t ctx);

int anet_metal_op_n_nodes(anet_metal_op_t ctx);

int anet_metal_op_encode(anet_metal_op_t ctx, int idx);

//
// available ops:
//

// tokens per expert
size_t anet_metal_op_mul_mat_id_extra_tpe(const struct anet_tensor * op);

// id map [n_tokens, n_expert]
size_t anet_metal_op_mul_mat_id_extra_ids(const struct anet_tensor * op);

// return true if we should use the FA vector kernel for this op
bool anet_metal_op_flash_attn_ext_use_vec(const struct anet_tensor * op);

size_t anet_metal_op_flash_attn_ext_extra_pad(const struct anet_tensor * op);
size_t anet_metal_op_flash_attn_ext_extra_blk(const struct anet_tensor * op);
size_t anet_metal_op_flash_attn_ext_extra_tmp(const struct anet_tensor * op);
size_t anet_metal_op_flash_attn_ext_extra_kv_f16(const struct anet_tensor * op);
size_t anet_metal_op_flash_attn_ext_extra_idx(const struct anet_tensor * op);
size_t anet_metal_op_flash_attn_ext_extra_rows(const struct anet_tensor * op);

size_t anet_metal_op_argmax_extra(const struct anet_tensor * op);

// return true if the top-k op uses the radix path
bool anet_metal_op_top_k_use_radix(const struct anet_tensor * op);

size_t anet_metal_op_top_k_extra(const struct anet_tensor * op);

size_t anet_metal_op_conv_2d_extra_tmp(const struct anet_tensor * op);

int anet_metal_op_concat            (anet_metal_op_t ctx, int idx);
int anet_metal_op_repeat            (anet_metal_op_t ctx, int idx);
int anet_metal_op_acc               (anet_metal_op_t ctx, int idx);
int anet_metal_op_unary             (anet_metal_op_t ctx, int idx);
int anet_metal_op_glu               (anet_metal_op_t ctx, int idx);
int anet_metal_op_sum               (anet_metal_op_t ctx, int idx);
int anet_metal_op_sum_rows          (anet_metal_op_t ctx, int idx);
int anet_metal_op_cumsum            (anet_metal_op_t ctx, int idx);
int anet_metal_op_get_rows          (anet_metal_op_t ctx, int idx);
int anet_metal_op_set_rows          (anet_metal_op_t ctx, int idx);
int anet_metal_op_diag              (anet_metal_op_t ctx, int idx);
int anet_metal_op_lightning_indexer (anet_metal_op_t ctx, int idx);
int anet_metal_op_top_k_mask        (anet_metal_op_t ctx, int idx);
int anet_metal_op_dsv4_hc           (anet_metal_op_t ctx, int idx);
int anet_metal_op_soft_max          (anet_metal_op_t ctx, int idx);
int anet_metal_op_ssm_conv          (anet_metal_op_t ctx, int idx);
int anet_metal_op_ssm_scan          (anet_metal_op_t ctx, int idx);
int anet_metal_op_rwkv              (anet_metal_op_t ctx, int idx);
int anet_metal_op_gated_delta_net   (anet_metal_op_t ctx, int idx);
int anet_metal_op_solve_tri         (anet_metal_op_t ctx, int idx);
int anet_metal_op_set               (anet_metal_op_t ctx, int idx);
int anet_metal_op_cpy               (anet_metal_op_t ctx, int idx);
int anet_metal_op_pool_1d           (anet_metal_op_t ctx, int idx);
int anet_metal_op_pool_2d           (anet_metal_op_t ctx, int idx);
int anet_metal_op_fwht              (anet_metal_op_t ctx, int idx);
int anet_metal_op_mul_mat           (anet_metal_op_t ctx, int idx);
int anet_metal_op_mul_mat_id        (anet_metal_op_t ctx, int idx);
int anet_metal_op_add_id            (anet_metal_op_t ctx, int idx);
int anet_metal_op_flash_attn_ext    (anet_metal_op_t ctx, int idx);
int anet_metal_op_bin               (anet_metal_op_t ctx, int idx);
int anet_metal_op_silu_back         (anet_metal_op_t ctx, int idx);
int anet_metal_op_l2_norm           (anet_metal_op_t ctx, int idx);
int anet_metal_op_group_norm        (anet_metal_op_t ctx, int idx);
int anet_metal_op_norm              (anet_metal_op_t ctx, int idx);
int anet_metal_op_rope              (anet_metal_op_t ctx, int idx);
int anet_metal_op_im2col            (anet_metal_op_t ctx, int idx);
int anet_metal_op_conv_2d           (anet_metal_op_t ctx, int idx);
int anet_metal_op_conv_2d_dw        (anet_metal_op_t ctx, int idx);
int anet_metal_op_conv_3d           (anet_metal_op_t ctx, int idx);
int anet_metal_op_conv_transpose_1d (anet_metal_op_t ctx, int idx);
int anet_metal_op_conv_transpose_2d (anet_metal_op_t ctx, int idx);
int anet_metal_op_col2im_1d         (anet_metal_op_t ctx, int idx);
int anet_metal_op_snake_fused       (anet_metal_op_t ctx, int idx);
int anet_metal_op_upscale           (anet_metal_op_t ctx, int idx);
int anet_metal_op_pad               (anet_metal_op_t ctx, int idx);
int anet_metal_op_pad_reflect_1d    (anet_metal_op_t ctx, int idx);
int anet_metal_op_roll              (anet_metal_op_t ctx, int idx);
int anet_metal_op_arange            (anet_metal_op_t ctx, int idx);
int anet_metal_op_timestep_embedding(anet_metal_op_t ctx, int idx);
int anet_metal_op_argmax            (anet_metal_op_t ctx, int idx);
int anet_metal_op_argsort           (anet_metal_op_t ctx, int idx);
int anet_metal_op_top_k             (anet_metal_op_t ctx, int idx);
int anet_metal_op_topk_moe          (anet_metal_op_t ctx, int idx);
int anet_metal_op_moe_reduce        (anet_metal_op_t ctx, int idx);
int anet_metal_op_tri               (anet_metal_op_t ctx, int idx);
int anet_metal_op_opt_step_adamw    (anet_metal_op_t ctx, int idx);
int anet_metal_op_opt_step_sgd      (anet_metal_op_t ctx, int idx);
int anet_metal_op_count_equal       (anet_metal_op_t ctx, int idx);

#ifdef __cplusplus
}
#endif
