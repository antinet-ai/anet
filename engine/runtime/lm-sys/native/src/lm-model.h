#pragma once

#include "lm.h"
#include "lm-arch.h"
#include "lm-graph.h"
#include "lm-hparams.h"
#include "lm-memory.h"
#include "lm-vocab.h"

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct lm_cparams;
struct lm_ubatch;
struct lm_model_loader;
struct lm_model;

// available models
enum llm_type {
    LLM_TYPE_UNKNOWN,
    LLM_TYPE_14M,
    LLM_TYPE_17M,
    LLM_TYPE_22M,
    LLM_TYPE_33M,
    LLM_TYPE_47M,
    LLM_TYPE_60M,
    LLM_TYPE_70M,
    LLM_TYPE_80M,
    LLM_TYPE_109M,
    LLM_TYPE_137M,
    LLM_TYPE_140M,
    LLM_TYPE_149M,
    LLM_TYPE_160M,
    LLM_TYPE_190M,
    LLM_TYPE_220M,
    LLM_TYPE_230M,
    LLM_TYPE_250M,
    LLM_TYPE_256M,
    LLM_TYPE_270M,
    LLM_TYPE_335M,
    LLM_TYPE_350M,
    LLM_TYPE_360M,
    LLM_TYPE_395M,
    LLM_TYPE_410M,
    LLM_TYPE_450M,
    LLM_TYPE_475M,
    LLM_TYPE_558M,
    LLM_TYPE_700M,
    LLM_TYPE_770M,
    LLM_TYPE_780M,
    LLM_TYPE_950M,
    LLM_TYPE_0_3B,
    LLM_TYPE_0_5B,
    LLM_TYPE_0_6B,
    LLM_TYPE_0_8B,
    LLM_TYPE_1B,
    LLM_TYPE_1_2B,
    LLM_TYPE_1_3B,
    LLM_TYPE_1_4B,
    LLM_TYPE_1_5B,
    LLM_TYPE_1_6B,
    LLM_TYPE_1_7B,
    LLM_TYPE_1_8B,
    LLM_TYPE_2B,
    LLM_TYPE_2_6B,
    LLM_TYPE_2_8B,
    LLM_TYPE_2_9B,
    LLM_TYPE_3B,
    LLM_TYPE_4B,
    LLM_TYPE_6B,
    LLM_TYPE_6_9B,
    LLM_TYPE_7B,
    LLM_TYPE_8B,
    LLM_TYPE_9B,
    LLM_TYPE_10B,
    LLM_TYPE_11B,
    LLM_TYPE_12B,
    LLM_TYPE_13B,
    LLM_TYPE_14B,
    LLM_TYPE_15B,
    LLM_TYPE_16B,
    LLM_TYPE_20B,
    LLM_TYPE_26B,
    LLM_TYPE_27B,
    LLM_TYPE_30B,
    LLM_TYPE_31B,
    LLM_TYPE_32B,
    LLM_TYPE_34B,
    LLM_TYPE_35B,
    LLM_TYPE_36B,
    LLM_TYPE_40B,
    LLM_TYPE_65B,
    LLM_TYPE_70B,
    LLM_TYPE_120B,
    LLM_TYPE_142B,
    LLM_TYPE_236B,
    LLM_TYPE_290B,
    LLM_TYPE_314B,
    LLM_TYPE_405B,
    LLM_TYPE_456B,
    LLM_TYPE_671B,
    LLM_TYPE_SMALL,
    LLM_TYPE_MEDIUM,
    LLM_TYPE_LARGE,
    LLM_TYPE_XL,
    LLM_TYPE_A1_7B,
    LLM_TYPE_A2_7B,
    LLM_TYPE_8x7B,
    LLM_TYPE_8x22B,
    LLM_TYPE_16x12B,
    LLM_TYPE_16x3_8B,
    LLM_TYPE_10B_128x3_66B,
    LLM_TYPE_57B_A14B,
    LLM_TYPE_816B_A42B,
    LLM_TYPE_78B_A3_5B,  // Bienenelfe1
    LLM_TYPE_17B_16E, // llama4 Scout
    LLM_TYPE_17B_128E, // llama4 Maverick
    LLM_TYPE_A13B,
    LLM_TYPE_1B_A400M, // Granite3 MoE
    LLM_TYPE_3B_A800M, // Granite3 MoE
    LLM_TYPE_7B_A1B,
    LLM_TYPE_8B_A1B, // lfm2moe
    LLM_TYPE_7_9B_A1_3B, // Ling-3.0-tiny
    LLM_TYPE_12B_A2_5B,
    LLM_TYPE_16B_A1B,
    LLM_TYPE_21B_A3B, // Ernie MoE small
    LLM_TYPE_24B_A2B, // lfm2moe
    LLM_TYPE_26B_A4B, // Gemma4
    LLM_TYPE_29B_A4B, // Raon-1 mini
    LLM_TYPE_30B_A3B,
    LLM_TYPE_31B_A3_5B,
    LLM_TYPE_32B_A9B, // Granite4 Hybrid
    LLM_TYPE_35B_A3B, // Qwen3.5
    LLM_TYPE_48B_A3B, // Kimi Linear
    LLM_TYPE_75B_A9B, // Nemotron 3 Puzzle
    LLM_TYPE_80B_A3B, // Qwen3 Next
    LLM_TYPE_A3B,     // Qwen3.8 Flash Next
    LLM_TYPE_100B_A6B,
    LLM_TYPE_102B_A12B, // Solar-Open
    LLM_TYPE_106B_A12B, // GLM-4.5-Air
    LLM_TYPE_118B_A8B,  // Laguna-S-2
    LLM_TYPE_120B_A12B, // Nemotron 3 Super
    LLM_TYPE_122B_A10B, // Qwen3.5
    LLM_TYPE_124B_A5_1B, // Ling-3.0-flash
    LLM_TYPE_196B_A11B, // Step3.5-Flash
    LLM_TYPE_230B_A10B, // Minimax M2
    LLM_TYPE_428B_A23B, // Minimax M3
    LLM_TYPE_235B_A22B,
    LLM_TYPE_288B_A19B, // dots3-note
    LLM_TYPE_300B_A47B, // Ernie MoE big
    LLM_TYPE_310B_A15B, // /MiMo-V2-Flash
    LLM_TYPE_355B_A32B, // GLM-4.5
    LLM_TYPE_397B_A17B, // Qwen3.5
    LLM_TYPE_685B_A37B, // DeepSeek V3.2
    LLM_TYPE_744B_A40B, // GLM-5
    LLM_TYPE_2_8T_A50B, // Kimi-K3
    LLM_TYPE_320B_A18B, // GLM-5.3-Flash
    LLM_TYPE_E2B,
    LLM_TYPE_E4B,
};

std::string lm_rope_scaling_type_name(lm_rope_scaling_type rope_scaling_type);
std::string lm_rope_section_order_name(lm_rope_section_order rope_section_order);

// Map a GGUF activation-name string to llm_ffn_op_type. Returns `fallback` if
// the string is empty or not recognized.
llm_ffn_op_type llm_ffn_op_type_from_string(const std::string & name, llm_ffn_op_type fallback, bool force_gated = true);

struct lm_layer_posnet {
    // resnet
    struct anet_tensor * norm1   = nullptr;
    struct anet_tensor * norm1_b = nullptr;

    struct anet_tensor * conv1   = nullptr;
    struct anet_tensor * conv1_b = nullptr;

    struct anet_tensor * norm2   = nullptr;
    struct anet_tensor * norm2_b = nullptr;

    struct anet_tensor * conv2   = nullptr;
    struct anet_tensor * conv2_b = nullptr;

    // attention
    struct anet_tensor * attn_norm   = nullptr;
    struct anet_tensor * attn_norm_b = nullptr;

    struct anet_tensor * attn_q   = nullptr;
    struct anet_tensor * attn_q_b = nullptr;

    struct anet_tensor * attn_k   = nullptr;
    struct anet_tensor * attn_k_b = nullptr;

    struct anet_tensor * attn_v   = nullptr;
    struct anet_tensor * attn_v_b = nullptr;

    struct anet_tensor * attn_o   = nullptr;
    struct anet_tensor * attn_o_b = nullptr;

    // normalize
    struct anet_tensor * norm   = nullptr;
    struct anet_tensor * norm_b = nullptr;
};

struct lm_layer_convnext {
    struct anet_tensor * dw   = nullptr;
    struct anet_tensor * dw_b = nullptr;

    struct anet_tensor * norm   = nullptr;
    struct anet_tensor * norm_b = nullptr;

    struct anet_tensor * pw1   = nullptr;
    struct anet_tensor * pw1_b = nullptr;

    struct anet_tensor * pw2   = nullptr;
    struct anet_tensor * pw2_b = nullptr;

    struct anet_tensor * gamma = nullptr;
};

struct lm_layer_shortconv {
    struct anet_tensor * in_proj  = nullptr;
    struct anet_tensor * conv     = nullptr;
    struct anet_tensor * out_proj = nullptr;
};

struct lm_layer_zaya1 {
    struct anet_tensor * cca_conv_grp   = nullptr;
    struct anet_tensor * cca_conv_grp_b = nullptr;
    struct anet_tensor * cca_temp       = nullptr;

    struct anet_tensor * attn_res_hs = nullptr;
    struct anet_tensor * ffn_res_hs  = nullptr;

    struct anet_tensor * router_eda     = nullptr;
    struct anet_tensor * router_norm    = nullptr;
    struct anet_tensor * router_fc1     = nullptr;
    struct anet_tensor * router_fc1_b   = nullptr;
    struct anet_tensor * router_fc2     = nullptr;
    struct anet_tensor * router_fc2_b   = nullptr;
    struct anet_tensor * router_out     = nullptr;
};

struct lm_layer_nextn {
    struct anet_tensor * eh_proj               = nullptr;
    struct anet_tensor * embed_tokens          = nullptr;
    struct anet_tensor * enorm                 = nullptr;
    struct anet_tensor * hnorm                 = nullptr;
    struct anet_tensor * shared_head_head      = nullptr;
    struct anet_tensor * shared_head_norm      = nullptr;

    // qwen4exp: the MTP block collapses its hyper-connection streams with its own mixer
    struct anet_tensor * hc_head_norm          = nullptr;
    struct anet_tensor * hc_head_down          = nullptr;
    struct anet_tensor * hc_head_up            = nullptr;
};

struct lm_layer_switch_lora {
    struct anet_tensor * a_q    = nullptr;
    struct anet_tensor * b_q    = nullptr;
    struct anet_tensor * a_k    = nullptr;
    struct anet_tensor * b_k    = nullptr;
    struct anet_tensor * a_v    = nullptr;
    struct anet_tensor * b_v    = nullptr;
    struct anet_tensor * a_o    = nullptr;
    struct anet_tensor * b_o    = nullptr;

    struct anet_tensor * a_gate = nullptr;
    struct anet_tensor * b_gate = nullptr;
    struct anet_tensor * a_up   = nullptr;
    struct anet_tensor * b_up   = nullptr;
    struct anet_tensor * a_down = nullptr;
    struct anet_tensor * b_down = nullptr;
};

struct lm_layer {
    // normalization
    struct anet_tensor * attn_norm       = nullptr;
    struct anet_tensor * attn_norm_b     = nullptr;
    struct anet_tensor * attn_norm_2     = nullptr;
    struct anet_tensor * attn_norm_2_b   = nullptr;
    struct anet_tensor * attn_q_norm     = nullptr;
    struct anet_tensor * attn_q_norm_b   = nullptr;
    struct anet_tensor * attn_k_norm     = nullptr;
    struct anet_tensor * attn_k_norm_b   = nullptr;
    struct anet_tensor * attn_out_norm   = nullptr;
    struct anet_tensor * attn_out_norm_b = nullptr;
    struct anet_tensor * attn_q_a_norm   = nullptr;
    struct anet_tensor * attn_kv_a_norm  = nullptr;
    struct anet_tensor * attn_sub_norm   = nullptr;
    struct anet_tensor * attn_post_norm  = nullptr;
    struct anet_tensor * ffn_sub_norm    = nullptr;
    struct anet_tensor * attn_norm_cross = nullptr;
    struct anet_tensor * attn_q_norm_cross = nullptr;
    struct anet_tensor * attn_k_norm_cross = nullptr;
    struct anet_tensor * attn_norm_enc   = nullptr;
    struct anet_tensor * ssm_norm        = nullptr;
    struct anet_tensor * ssm_dt_norm     = nullptr;
    struct anet_tensor * ssm_b_norm      = nullptr;
    struct anet_tensor * ssm_c_norm      = nullptr;

    // attention
    struct anet_tensor * wq        = nullptr;
    struct anet_tensor * wk        = nullptr;
    struct anet_tensor * wv        = nullptr;
    struct anet_tensor * k_cache_s = nullptr;
    struct anet_tensor * v_cache_s = nullptr;
    struct anet_tensor * wo        = nullptr;
    struct anet_tensor * wqkv      = nullptr;
    struct anet_tensor * wg        = nullptr;
    struct anet_tensor * wq_a      = nullptr;
    struct anet_tensor * wq_b      = nullptr;
    struct anet_tensor * wkv_a_mqa = nullptr;
    struct anet_tensor * wkv_b     = nullptr;
    struct anet_tensor * wkv       = nullptr;
    struct anet_tensor * wk_b      = nullptr;
    struct anet_tensor * wv_b      = nullptr;
    struct anet_tensor * wqkv_b    = nullptr;
    struct anet_tensor * wo_a      = nullptr;
    struct anet_tensor * wo_b      = nullptr;
    struct anet_tensor * wq_cross  = nullptr;
    struct anet_tensor * wk_cross  = nullptr;
    struct anet_tensor * wv_cross  = nullptr;
    struct anet_tensor * wo_cross  = nullptr;
    struct anet_tensor * wq_enc    = nullptr;
    struct anet_tensor * wk_enc    = nullptr;
    struct anet_tensor * wv_enc    = nullptr;
    struct anet_tensor * wo_enc    = nullptr;
    struct anet_tensor * wqkv_gate = nullptr;
    struct anet_tensor * wqkv_gate_b = nullptr;
    // K2 Horizon MoVA
    struct anet_tensor * attn_v_gate   = nullptr;
    struct anet_tensor * attn_v_gate_b = nullptr;
    struct anet_tensor * attn_v_exps   = nullptr;

    // relative position bias
    struct anet_tensor * attn_rel_b       = nullptr;
    struct anet_tensor * attn_rel_b_enc   = nullptr;
    struct anet_tensor * attn_rel_b_cross = nullptr;

    // normalization
    struct anet_tensor * ffn_norm         = nullptr;
    struct anet_tensor * ffn_norm_b       = nullptr;
    struct anet_tensor * ffn_post_norm    = nullptr;
    struct anet_tensor * ffn_post_norm_1  = nullptr; // gemma4
    struct anet_tensor * ffn_post_norm_2  = nullptr; // gemma4
    struct anet_tensor * ffn_pre_norm_2   = nullptr; // gemma4
    struct anet_tensor * ffn_norm_ada_down = nullptr; // voxtral realtime
    struct anet_tensor * ffn_norm_ada_up   = nullptr; // voxtral realtime
    struct anet_tensor * layer_out_norm   = nullptr;
    struct anet_tensor * layer_out_norm_b = nullptr;
    struct anet_tensor * ffn_norm_exps    = nullptr;
    struct anet_tensor * ffn_norm_enc     = nullptr;

    // ff
    struct anet_tensor * ffn_gate     = nullptr; // w1
    struct anet_tensor * ffn_down     = nullptr; // w2
    struct anet_tensor * ffn_up       = nullptr; // w3
    struct anet_tensor * ffn_gate_enc = nullptr;
    struct anet_tensor * ffn_down_enc = nullptr;
    struct anet_tensor * ffn_up_enc   = nullptr;

    // ff MoE
    struct anet_tensor * ffn_gate_inp      = nullptr;
    struct anet_tensor * ffn_gate_inp_s    = nullptr; // gemma4
    struct anet_tensor * ffn_gate_exps     = nullptr;
    struct anet_tensor * ffn_down_exps     = nullptr;
    struct anet_tensor * ffn_up_exps       = nullptr;
    struct anet_tensor * ffn_gate_up_exps  = nullptr;
    struct anet_tensor * ffn_gate_inp_b    = nullptr;
    struct anet_tensor * ffn_gate_exps_b   = nullptr;
    struct anet_tensor * ffn_down_exps_b   = nullptr;
    struct anet_tensor * ffn_up_exps_b     = nullptr;
    struct anet_tensor * ffn_gate_up_exps_b = nullptr;

    // ff MoE latent proj
    struct anet_tensor * ffn_latent_down = nullptr;
    struct anet_tensor * ffn_latent_up   = nullptr;

    // ff MoE norms around the experts, in latent space
    struct anet_tensor * ffn_pre_exp_norm  = nullptr;
    struct anet_tensor * ffn_post_exp_norm = nullptr;

    // ff shared expert output norm
    struct anet_tensor * ffn_post_shexp_norm = nullptr;

    // norm preserving residual coefficients
    struct anet_tensor * attn_resid_alpha = nullptr;
    struct anet_tensor * attn_resid_beta  = nullptr;
    struct anet_tensor * ffn_resid_alpha  = nullptr;
    struct anet_tensor * ffn_resid_beta   = nullptr;

    // value residual mix
    struct anet_tensor * attn_vres_lambda = nullptr;

    // ff shared expert (shexp)
    struct anet_tensor * ffn_gate_inp_shexp = nullptr;
    struct anet_tensor * ffn_gate_shexp     = nullptr;
    struct anet_tensor * ffn_down_shexp     = nullptr;
    struct anet_tensor * ffn_up_shexp       = nullptr;

    // ff adjugate experts (chexps)
    struct anet_tensor * ffn_gate_chexps     = nullptr;
    struct anet_tensor * ffn_down_chexps     = nullptr;
    struct anet_tensor * ffn_up_chexps       = nullptr;

    // ff bias
    struct anet_tensor * ffn_gate_b = nullptr;
    struct anet_tensor * ffn_down_b = nullptr; // b2
    struct anet_tensor * ffn_up_b   = nullptr; // b3
    struct anet_tensor * ffn_act    = nullptr;
    struct anet_tensor * ffn_exp_probs_b = nullptr;
    struct anet_tensor * ffn_exp_probs_b_vl = nullptr; // deepseek4 vision (bias for image tokens)
    struct anet_tensor * ffn_gate_tid2eid = nullptr;

    struct anet_tensor * dflash_attn_conv_base = nullptr;
    struct anet_tensor * dflash_attn_conv_proj = nullptr;
    struct anet_tensor * dflash_ffn_conv_base  = nullptr;
    struct anet_tensor * dflash_ffn_conv_proj  = nullptr;

    // per-layer context K/V from mixed target features (Inkling2 DSpark)
    struct anet_tensor * dflash_ctx_mix         = nullptr;
    struct anet_tensor * dflash_ctx_norm        = nullptr;
    struct anet_tensor * dflash_wk_ctx          = nullptr;
    struct anet_tensor * dflash_wv_ctx          = nullptr;
    struct anet_tensor * dflash_attn_k_ctx_norm = nullptr;

    struct anet_tensor * lilicorr_attn_norm       = nullptr;
    struct anet_tensor * lilicorr_mlp_norm        = nullptr;
    struct anet_tensor * lilicorr_attn_in_proj    = nullptr;
    struct anet_tensor * lilicorr_attn_in_proj_b  = nullptr;
    struct anet_tensor * lilicorr_attn_out_proj   = nullptr;
    struct anet_tensor * lilicorr_attn_out_proj_b = nullptr;
    struct anet_tensor * lilicorr_mlp_0           = nullptr;
    struct anet_tensor * lilicorr_mlp_0_b         = nullptr;
    struct anet_tensor * lilicorr_mlp_2           = nullptr;
    struct anet_tensor * lilicorr_mlp_2_b         = nullptr;

    // mamba proj
    struct anet_tensor * ssm_in  = nullptr;
    struct anet_tensor * ssm_x   = nullptr;
    struct anet_tensor * ssm_dt  = nullptr;
    struct anet_tensor * ssm_out = nullptr;

    // mamba
    struct anet_tensor * ssm_conv1d = nullptr;
    struct anet_tensor * ssm_a      = nullptr;
    struct anet_tensor * ssm_d      = nullptr;

    // mamba bias
    struct anet_tensor * ssm_conv1d_b = nullptr;
    struct anet_tensor * ssm_dt_b     = nullptr;

    // qwen3next
    struct anet_tensor * ssm_beta_alpha = nullptr;

    // qwen3.5
    struct anet_tensor * ssm_alpha = nullptr;

    // rwkv
    struct anet_tensor * time_mix_w1         = nullptr;
    struct anet_tensor * time_mix_w2         = nullptr;
    struct anet_tensor * time_mix_lerp_x     = nullptr;
    struct anet_tensor * time_mix_lerp_w     = nullptr;
    struct anet_tensor * time_mix_lerp_k     = nullptr;
    struct anet_tensor * time_mix_lerp_v     = nullptr;
    struct anet_tensor * time_mix_lerp_r     = nullptr;
    struct anet_tensor * time_mix_lerp_g     = nullptr;
    struct anet_tensor * time_mix_lerp_fused = nullptr;

    struct anet_tensor * time_mix_first        = nullptr;
    struct anet_tensor * time_mix_decay        = nullptr;
    struct anet_tensor * time_mix_decay_w1     = nullptr;
    struct anet_tensor * time_mix_decay_w2     = nullptr;
    struct anet_tensor * time_mix_key          = nullptr;
    struct anet_tensor * time_mix_key_b        = nullptr;
    struct anet_tensor * time_mix_value        = nullptr;
    struct anet_tensor * time_mix_value_b      = nullptr;
    struct anet_tensor * time_mix_receptance   = nullptr;
    struct anet_tensor * time_mix_receptance_b = nullptr;
    struct anet_tensor * time_mix_gate         = nullptr;

    // rwkv7
    struct anet_tensor * time_mix_w0         = nullptr;
    struct anet_tensor * time_mix_a0         = nullptr;
    struct anet_tensor * time_mix_a1         = nullptr;
    struct anet_tensor * time_mix_a2         = nullptr;
    struct anet_tensor * time_mix_v0         = nullptr;
    struct anet_tensor * time_mix_v1         = nullptr;
    struct anet_tensor * time_mix_v2         = nullptr;
    struct anet_tensor * time_mix_g1         = nullptr;
    struct anet_tensor * time_mix_g2         = nullptr;
    struct anet_tensor * time_mix_k_k        = nullptr;
    struct anet_tensor * time_mix_k_a        = nullptr;
    struct anet_tensor * time_mix_r_k        = nullptr;

    struct anet_tensor * time_mix_ln     = nullptr;
    struct anet_tensor * time_mix_ln_b   = nullptr;
    struct anet_tensor * time_mix_output = nullptr;

    struct anet_tensor * channel_mix_lerp_k = nullptr;
    struct anet_tensor * channel_mix_lerp_r = nullptr;

    struct anet_tensor * channel_mix_key        = nullptr;
    struct anet_tensor * channel_mix_receptance = nullptr;
    struct anet_tensor * channel_mix_value      = nullptr;

    // long rope factors
    struct anet_tensor * rope_long  = nullptr;
    struct anet_tensor * rope_short = nullptr;
    struct anet_tensor * rope_freqs = nullptr;

    // altup & laurel
    struct anet_tensor * per_layer_inp_gate   = nullptr;
    struct anet_tensor * per_layer_proj       = nullptr;
    struct anet_tensor * per_layer_post_norm  = nullptr;
    struct anet_tensor * altup_correct_coef   = nullptr;
    struct anet_tensor * altup_correct_scale  = nullptr;
    struct anet_tensor * altup_predict_coef   = nullptr;
    struct anet_tensor * altup_router         = nullptr;
    struct anet_tensor * altup_router_norm    = nullptr;
    struct anet_tensor * laurel_l             = nullptr;
    struct anet_tensor * laurel_r             = nullptr;
    struct anet_tensor * laurel_post_norm     = nullptr;

    // openai-moe
    struct anet_tensor * attn_sinks = nullptr;

    // quark
    struct anet_tensor * attn_value_res_z      = nullptr;
    struct anet_tensor * attn_value_res_lambda = nullptr;
    struct anet_tensor * local_mix             = nullptr;

    // DeepSeek-V4
    struct anet_tensor * attn_kv_norm = nullptr;
    struct anet_tensor * hc_attn_fn   = nullptr;
    struct anet_tensor * hc_attn_base = nullptr;
    struct anet_tensor * hc_attn_scale = nullptr;
    struct anet_tensor * hc_ffn_fn    = nullptr;
    struct anet_tensor * hc_ffn_base  = nullptr;
    struct anet_tensor * hc_ffn_scale = nullptr;
    struct anet_tensor * attn_comp_wkv   = nullptr;
    struct anet_tensor * attn_comp_wgate = nullptr;
    struct anet_tensor * attn_comp_ape   = nullptr;
    struct anet_tensor * attn_comp_norm  = nullptr;
    struct anet_tensor * indexer_comp_wkv   = nullptr;
    struct anet_tensor * indexer_comp_wgate = nullptr;
    struct anet_tensor * indexer_comp_ape   = nullptr;
    struct anet_tensor * indexer_comp_norm  = nullptr;

    // cogvlm
    struct anet_tensor * visexp_attn_wqkv = nullptr;
    struct anet_tensor * visexp_attn_wo   = nullptr;
    struct anet_tensor * visexp_ffn_gate  = nullptr;
    struct anet_tensor * visexp_ffn_down  = nullptr;
    struct anet_tensor * visexp_ffn_up    = nullptr;

    // xIELU activation parameters for Apertus
    struct anet_tensor * ffn_act_alpha_n = nullptr;
    struct anet_tensor * ffn_act_alpha_p = nullptr;
    struct anet_tensor * ffn_act_beta    = nullptr;
    struct anet_tensor * ffn_act_eps     = nullptr;

    // Kimi Linear KDA (using ssm_ prefix for consistency)
    // Note: ssm_dt_b already exists above (mamba bias), reused for Kimi dt_bias
    struct anet_tensor * ssm_q_conv = nullptr;
    struct anet_tensor * ssm_k_conv = nullptr;
    struct anet_tensor * ssm_v_conv = nullptr;
    struct anet_tensor * ssm_f_a    = nullptr;
    struct anet_tensor * ssm_f_b    = nullptr;
    struct anet_tensor * ssm_beta   = nullptr;
    struct anet_tensor * ssm_rda    = nullptr;
    struct anet_tensor * ssm_g_a    = nullptr;
    struct anet_tensor * ssm_g_b    = nullptr;
    struct anet_tensor * ssm_o_norm = nullptr;

    // kimi-k3
    struct anet_tensor * ssm_g           = nullptr; // full-rank KDA gate (replaces ssm_g_a/ssm_g_b)
    struct anet_tensor * attn_res_score  = nullptr; // fused res_norm*res_proj, pre-attention
    struct anet_tensor * ffn_res_score   = nullptr; // fused res_norm*res_proj, pre-FFN
    struct anet_tensor * ffn_routed_down = nullptr; // latent MoE: n_embd -> n_expert_latent
    struct anet_tensor * ffn_routed_up   = nullptr; // latent MoE: n_expert_latent -> n_embd
    struct anet_tensor * ffn_routed_norm = nullptr;

    // DSA (deepseek sparse attention)
    struct anet_tensor * indexer_k_norm   = nullptr;
    struct anet_tensor * indexer_k_norm_b = nullptr;
    struct anet_tensor * indexer_proj     = nullptr;
    struct anet_tensor * indexer_attn_k   = nullptr;
    struct anet_tensor * indexer_attn_q_b = nullptr; // note: for lora a/b, not bias
    struct anet_tensor * indexer_q_norm   = nullptr;
    struct anet_tensor * indexer_q_norm_b = nullptr;

    // SSMax: per-head query scale s * log(pos + 1) + b
    struct anet_tensor * attn_ssmax_s    = nullptr;
    struct anet_tensor * attn_ssmax_b    = nullptr;
    struct anet_tensor * indexer_ssmax_s = nullptr;
    struct anet_tensor * indexer_ssmax_b = nullptr;

    // glm5-next k-pool indexer
    struct anet_tensor * indexer_kpool_gate = nullptr;
    struct anet_tensor * indexer_kpool_ape  = nullptr;
    // hy_v4_flash: what the k-pool pools
    struct anet_tensor * indexer_kpool_value = nullptr;

    // deepseek41
    struct anet_tensor * engram_kv   = nullptr;
    struct anet_tensor * engram_gate = nullptr; // q_weight*k_weight folded
    // hy_v4_flash: engram_kv bias, per-head norm of the looked-up rows, scale and offset of the delta
    struct anet_tensor * engram_kv_b        = nullptr;
    struct anet_tensor * engram_lookup_norm = nullptr;
    struct anet_tensor * engram_pre_gamma   = nullptr;
    struct anet_tensor * engram_hc_scale    = nullptr;

    // MSA
    struct anet_tensor * index_q_proj = nullptr;
    struct anet_tensor * index_k_proj = nullptr;
    struct anet_tensor * index_q_norm = nullptr;
    struct anet_tensor * index_k_norm = nullptr;

    struct anet_tensor * hc_attn_norm   = nullptr;
    struct anet_tensor * hc_attn_down   = nullptr;
    struct anet_tensor * hc_attn_up     = nullptr;
    struct anet_tensor * hc_attn_inject = nullptr;
    struct anet_tensor * hc_ffn_norm    = nullptr;
    struct anet_tensor * hc_ffn_down    = nullptr;
    struct anet_tensor * hc_ffn_up      = nullptr;
    struct anet_tensor * hc_ffn_inject  = nullptr;
    struct anet_tensor * hc_attn_down_inject = nullptr; // [hc_attn_down | hc_attn_inject] in one weight
    struct anet_tensor * hc_ffn_down_inject  = nullptr; // [hc_ffn_down | hc_ffn_inject] in one weight
    struct anet_tensor * wqkv_z              = nullptr; // [wqkv | wqkv_gate] in one weight
    struct anet_tensor * ssm_beta_alpha_cat  = nullptr; // [ssm_beta | ssm_alpha] in one weight, unlike the grouped ssm_beta_alpha

    struct anet_tensor * ple_key        = nullptr;
    struct anet_tensor * ple_value      = nullptr;
    struct anet_tensor * ple_norm_key   = nullptr;
    struct anet_tensor * ple_norm_query = nullptr;
    struct anet_tensor * ple_norm_conv  = nullptr;
    struct anet_tensor * ple_conv1d     = nullptr;

    // gemma4 layer output scale, reused for talkie embedding skip scale
    struct anet_tensor * out_scale = nullptr;

    // metis16 per-pass hyper-connection mixes, attention pass LoRA, expert route embeddings
    struct anet_tensor * hc_attn_mix         = nullptr;
    struct anet_tensor * hc_moe_read         = nullptr;
    struct anet_tensor * hc_attn_read        = nullptr;
    struct anet_tensor * hc_attn_write       = nullptr;
    struct anet_tensor * hc_ffn_mix          = nullptr;
    struct anet_tensor * hc_ffn_read         = nullptr;
    struct anet_tensor * hc_ffn_write        = nullptr;
    struct anet_tensor * attn_pass_lora_down = nullptr;
    struct anet_tensor * attn_pass_lora_up   = nullptr;
    struct anet_tensor * attn_pass_gate      = nullptr;
    struct anet_tensor * ffn_exp_embd        = nullptr;

    // limite
    struct anet_tensor * attn_ve_gate     = nullptr;
    struct anet_tensor * attn_xsa_alpha   = nullptr;
    struct anet_tensor * attn_resid_scale   = nullptr;
    struct anet_tensor * attn_resid_scale_b = nullptr;
    struct anet_tensor * ffn_resid_scale    = nullptr;
    struct anet_tensor * ffn_resid_scale_b  = nullptr;
    struct anet_tensor * mudd_down        = nullptr;
    struct anet_tensor * mudd_up          = nullptr;
    struct anet_tensor * mudd_up_b        = nullptr;

    // inkling2
    struct anet_tensor * attn_rel         = nullptr;
    struct anet_tensor * attn_rel_bias    = nullptr;
    struct anet_tensor * attn_q_clip      = nullptr;
    struct anet_tensor * attn_rel_clip    = nullptr;
    struct anet_tensor * attn_sink_proj   = nullptr;
    struct anet_tensor * attn_q_inp_norm  = nullptr;
    struct anet_tensor * attn_k_inp_norm  = nullptr;
    struct anet_tensor * attn_v_inp_norm  = nullptr;
    struct anet_tensor * attn_k_conv      = nullptr;
    struct anet_tensor * attn_v_conv      = nullptr;
    struct anet_tensor * attn_k_conv_proj = nullptr;
    struct anet_tensor * attn_v_conv_proj = nullptr;
    struct anet_tensor * attn_post_conv   = nullptr;
    struct anet_tensor * attn_res_query   = nullptr;
    struct anet_tensor * ffn_post_conv    = nullptr;
    struct anet_tensor * ffn_res_query    = nullptr;

    struct lm_layer_posnet posnet;

    struct lm_layer_convnext convnext;

    struct lm_layer_shortconv shortconv;

    struct lm_layer_zaya1 zaya1;

    struct lm_layer_nextn nextn;

    struct lm_layer_switch_lora switch_lora;
};

struct lm_device {
    bool is_meta;

    anet_backend_dev_t dev;
};

struct lm_meta_device_get_split_state_userdata {
    size_t                     n_devices;
    const struct lm_model * model;
};

struct anet_backend_meta_split_state lm_meta_device_get_split_state(const struct anet_tensor * tensor, void * userdata);

struct lm_prec_policy {
    // the key is the weight tensor `res->src[0]`, stores the recommended accumulation type of the op
    std::unordered_map<const anet_tensor *, anet_prec> prec_acc;

    // the key is the weight tensor `res->src[0]`, stores the recommended activation precision type
    std::unordered_map<const anet_tensor *, anet_prec> prec_src1;

    bool apply(anet_tensor * res, const anet_tensor * w = nullptr) const;

    void set_acc(const anet_tensor * w, anet_prec prec) {
        if (w) {
            prec_acc[w] = prec;
        }
    }

    void set_src1(const anet_tensor * w, anet_prec prec) {
        if (w) {
            prec_src1[w] = prec;
        }
    }

    anet_prec get_src1(const anet_tensor * w) const {
        const auto it = prec_src1.find(w);
        return it != prec_src1.end() ? it->second : ANET_PREC_UNDEFINED;
    }

    void load(lm_model_loader & ml, const lm_model & model);
};

// transform of a folded weight, applied to the matmul input: optional sign flip, then the normalized block Hadamard rotation
struct lm_hadamard_transform {
    anet_tensor * rot;
    anet_tensor * signs; // nullptr for identity sign mode

    // if perm_rep > 1, permute the input from tiled head order [hd, nk, rep] to grouped order [hd, rep, nk] before signs and rotation
    int64_t perm_hd  = 0;
    int64_t perm_nk  = 0;
    int64_t perm_rep = 0;

    // ssm_out of a gated delta net gets its value heads in tiled order, but the fold used grouped order
    // record the head geometry for that permutation, return false if it does not match the input width
    bool set_gdn_v_perm(int64_t n_in, int64_t n_v, int64_t n_k) {
        if (n_k <= 0 || n_v <= 0 || n_v % n_k != 0 || n_in % n_v != 0) {
            return false;
        }
        perm_hd  = n_in / n_v;
        perm_nk  = n_k;
        perm_rep = n_v / n_k;
        return true;
    }
};
using lm_hadamard_rotations = std::unordered_map<const anet_tensor *, lm_hadamard_transform>;

// ".scale" / ".input_scale" tensors of the matmul weights, keyed by weight
struct lm_weight_scales {
    std::unordered_map<const anet_tensor *, anet_tensor *> scale;
    std::unordered_map<const anet_tensor *, anet_tensor *> input_scale;

    anet_tensor * get(const anet_tensor * w) const {
        auto it = scale.find(w);
        if (it == scale.end() && w->view_src) {
            it = scale.find(w->view_src);
            // only per-tensor scales are supported for views of a weight
            ANET_ASSERT(it == scale.end() || anet_nelements(it->second) == 1);
        }
        return it == scale.end() ? nullptr : it->second;
    }

    anet_tensor * get_input(const anet_tensor * w) const {
        auto it = input_scale.find(w);
        if (it == input_scale.end() && w->view_src) {
            it = input_scale.find(w->view_src);
            // only per-tensor scales are supported for views of a weight
            ANET_ASSERT(it == input_scale.end() || anet_nelements(it->second) == 1);
        }
        return it == input_scale.end() ? nullptr : it->second;
    }
};

struct lm_hadamard {
    // names and sign data come from the GGUF metadata in load_hparams, the transforms are made in load_tensors
    std::unordered_map<std::string, uint32_t> weight_blocks;
    std::unordered_map<std::string, uint32_t> inverse_blocks;

    std::map<uint32_t, std::vector<int32_t>> sign_data;

    bool gdn_v_grouped = false;
    bool tied_output = false;

    lm_hadamard_rotations rot; // folded weight -> activation transform
    lm_hadamard_rotations inv; // latent lookup table -> inverse transform
};

struct lm_rope_params {
    int32_t n_rot      = 0; // 0 if the layer has no RoPE
    int32_t n_offs     = 0; // first rotated dim in a cached K head
    int32_t type       = LM_ROPE_TYPE_NONE;
    int32_t n_ctx_orig = 0;

    float freq_base   = 0.0f;
    float freq_scale  = 0.0f;
    float ext_factor  = 0.0f;
    float attn_factor = 0.0f;
    float beta_fast   = 0.0f;
    float beta_slow   = 0.0f;

    anet_tensor * factors = nullptr;
    anet_tensor * k_norm  = nullptr; // K norm weight applied after RoPE, a K-shift has to undo it
};

struct lm_model {
    llm_type type = LLM_TYPE_UNKNOWN;
    llm_arch arch = LLM_ARCH_UNKNOWN;

    std::string name = "n/a";

    lm_hparams hparams = {};
    lm_vocab   vocab;

    // per-tensor activation precision policy
    lm_prec_policy prec_policy;

    lm_hadamard hdmd;

    lm_weight_scales w_scales;

    // see lm_model_set_attn_rot
    bool attn_rot = true;

    // for classifier models
    std::vector<std::string> classifier_labels;
    std::vector<std::string> decision_labels;

    // "<arch>.decision.calibration.<name>" -> raw, calibrated, raw, calibrated, ...
    std::map<std::string, std::vector<float>> decision_calibration;

    // deepseek41 Engram: token id -> id of its normalized form, hashed into the n-grams
    std::vector<int32_t> engram_token_map;
    // hy_v4_flash Engram: n_modules*ngram_size hash multipliers, more than hparams.ple_layer_multipliers holds
    std::vector<uint64_t> engram_multipliers;

    struct anet_tensor * tok_embd   = nullptr;
    struct anet_tensor * type_embd  = nullptr;
    struct anet_tensor * pos_embd   = nullptr;
    struct anet_tensor * tok_norm   = nullptr;
    struct anet_tensor * tok_norm_b = nullptr;

    struct anet_tensor * output_norm     = nullptr;
    struct anet_tensor * output_res_score = nullptr; // kimi-k3: final cross-layer residual mix
    struct anet_tensor * output_res_query = nullptr; // inkling2: query of the final attention-residual mix
    struct anet_tensor * output_norm_b   = nullptr;
    struct anet_tensor * output          = nullptr;
    struct anet_tensor * output_b        = nullptr;
    struct anet_tensor * output_norm_enc = nullptr;

    // NextN/MTP model-level projections
    struct anet_tensor * nextn_proj_pre  = nullptr;
    struct anet_tensor * nextn_proj_post = nullptr;

    // hrm-text initial low-cycle state
    struct anet_tensor * hrm_z_l_init = nullptr;

    // metis16 hyper-connection stream embeddings, depth memory and continuation head
    struct anet_tensor * stream_embd             = nullptr;
    struct anet_tensor * depth_mem_state_write   = nullptr;
    struct anet_tensor * depth_mem_meta_write    = nullptr;
    struct anet_tensor * depth_mem_entry_bias    = nullptr;
    struct anet_tensor * depth_mem_query         = nullptr;
    struct anet_tensor * depth_mem_query_b       = nullptr;
    struct anet_tensor * depth_mem_key           = nullptr;
    struct anet_tensor * depth_mem_key_b         = nullptr;
    struct anet_tensor * depth_mem_value         = nullptr;
    struct anet_tensor * depth_mem_value_b       = nullptr;
    struct anet_tensor * depth_mem_out           = nullptr;
    struct anet_tensor * depth_mem_out_b         = nullptr;
    struct anet_tensor * depth_mem_route_state   = nullptr;
    struct anet_tensor * depth_mem_route_retr    = nullptr;
    struct anet_tensor * depth_mem_route_diff    = nullptr;
    struct anet_tensor * depth_mem_route_hist    = nullptr;
    struct anet_tensor * depth_mem_route_b       = nullptr;
    struct anet_tensor * depth_mem_stream_gate   = nullptr;
    struct anet_tensor * depth_mem_stream_gate_b = nullptr;
    struct anet_tensor * cont_hidden_state       = nullptr;
    struct anet_tensor * cont_hidden_retr        = nullptr;
    struct anet_tensor * cont_hidden_diff        = nullptr;
    struct anet_tensor * cont_hidden_route       = nullptr;
    struct anet_tensor * cont_hidden_b           = nullptr;
    struct anet_tensor * cont_output             = nullptr;
    struct anet_tensor * cont_output_b           = nullptr;

    // DeepSeek-V4
    struct anet_tensor * hc_head_fn    = nullptr;
    struct anet_tensor * hc_head_read  = nullptr;
    struct anet_tensor * hc_head_base  = nullptr;
    struct anet_tensor * hc_head_scale = nullptr;

    // classifier
    struct anet_tensor * cls       = nullptr;
    struct anet_tensor * cls_b     = nullptr;
    struct anet_tensor * cls_out   = nullptr;
    struct anet_tensor * cls_out_b = nullptr;
    struct anet_tensor * cls_norm  = nullptr;
    struct anet_tensor * cls_norm_b = nullptr;

    struct anet_tensor * conv1d   = nullptr;
    struct anet_tensor * conv1d_b = nullptr;

    // gemma3n altup
    struct anet_tensor * altup_proj           = nullptr;
    struct anet_tensor * altup_unembd_proj    = nullptr;
    struct anet_tensor * per_layer_tok_embd   = nullptr;
    struct anet_tensor * per_layer_tok_embd_s = nullptr; // optional scalar scale of an FP8 table
    float per_layer_tok_embd_scale            = 1.0f;    // value of per_layer_tok_embd_s, read after load

    // limite value embeddings
    struct anet_tensor * value_embd = nullptr;

    struct anet_tensor * hc_head_norm = nullptr;
    struct anet_tensor * hc_head_down = nullptr;
    struct anet_tensor * hc_head_up   = nullptr;
    struct anet_tensor * per_layer_model_proj = nullptr;
    struct anet_tensor * per_layer_proj_norm  = nullptr;

    // eagle3 / dflash feature fusion layer
    struct anet_tensor * fc   = nullptr;
    struct anet_tensor * d2t = nullptr;  // draft to target vocabulary mapping

    // dspark
    struct anet_tensor * fc_norm = nullptr;
    struct anet_tensor * dspark_markov_w1   = nullptr;
    struct anet_tensor * dspark_markov_w2   = nullptr;
    struct anet_tensor * dspark_conf_proj   = nullptr;
    struct anet_tensor * dspark_conf_proj_b = nullptr;
    struct anet_tensor * dspark_joint_proj   = nullptr; // rnn markov head
    struct anet_tensor * dspark_joint_proj_b = nullptr;
    struct anet_tensor * dspark_mask_embd    = nullptr; // per-slot mask embeddings
    struct anet_tensor * dspark_markov_w2_b      = nullptr;
    struct anet_tensor * dspark_markov_ctx_mix   = nullptr; // rnn markov head: f_rnn from target features
    struct anet_tensor * dspark_markov_ctx_norm  = nullptr;

    // zaya1
    struct anet_tensor * res_scale_in   = nullptr;
    struct anet_tensor * res_scale_in_b = nullptr;

    struct anet_tensor * dflash_selector_prev   = nullptr;
    struct anet_tensor * dflash_selector_next   = nullptr;
    struct anet_tensor * dflash_selector_hidden = nullptr;

    struct anet_tensor * lilicorr_token_proj          = nullptr;
    struct anet_tensor * lilicorr_token_proj_b        = nullptr;
    struct anet_tensor * lilicorr_pass_hidden_proj    = nullptr;
    struct anet_tensor * lilicorr_pass_hidden_proj_b  = nullptr;
    struct anet_tensor * lilicorr_feature_norm        = nullptr;
    struct anet_tensor * lilicorr_feature_norm_b      = nullptr;
    struct anet_tensor * lilicorr_feature_mlp_1       = nullptr;
    struct anet_tensor * lilicorr_feature_mlp_1_b     = nullptr;
    struct anet_tensor * lilicorr_feature_mlp_3       = nullptr;
    struct anet_tensor * lilicorr_feature_mlp_3_b     = nullptr;
    struct anet_tensor * lilicorr_slot_embedding      = nullptr;
    struct anet_tensor * lilicorr_rank_embedding      = nullptr;
    struct anet_tensor * lilicorr_attention_bias      = nullptr;
    struct anet_tensor * lilicorr_context_proj        = nullptr;
    struct anet_tensor * lilicorr_context_proj_b      = nullptr;
    struct anet_tensor * lilicorr_output_norm         = nullptr;
    struct anet_tensor * lilicorr_anchor_norm         = nullptr;
    struct anet_tensor * lilicorr_factor_input_proj   = nullptr;
    struct anet_tensor * lilicorr_factor_input_proj_b = nullptr;
    struct anet_tensor * lilicorr_out_head            = nullptr;
    struct anet_tensor * lilicorr_out_head_b          = nullptr;
    struct anet_tensor * lilicorr_in_head             = nullptr;
    struct anet_tensor * lilicorr_in_head_b           = nullptr;
    struct anet_tensor * lilicorr_anchor_out_head     = nullptr;
    struct anet_tensor * lilicorr_anchor_out_head_b   = nullptr;

    // unified vector to store target-model extracted layer ids in eagle3, dflash, etc.
    std::vector<int32_t> target_layer_ids;

    std::vector<lm_layer> layers;

    // Trailing KV slots share the weights and device of these layers.
    std::vector<uint32_t> layer_reuse;

    //Dense linear projections for SentenceTransformers models like embeddinggemma
    // For Sentence Transformers models structure see
    // https://sbert.net/docs/sentence_transformer/usage/custom_models.html#structure-of-sentence-transformer-models
    struct anet_tensor * dense_2_out_layers   = nullptr;
    struct anet_tensor * dense_2_out_layers_b = nullptr;
    struct anet_tensor * dense_3_out_layers   = nullptr;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // the gguf metadata string arrays kept after load, see load_hparams()
    std::unordered_map<std::string, std::vector<std::string>> gguf_kv_arr;

    // list of devices used in this model
    std::vector<lm_device> devices;

    // the model files memory mapped in host memory
    struct mapping {
        std::string  path;
        const void * addr;
        size_t       size;
    };
    std::vector<mapping> get_mappings() const;

    // for quantize-stats only
    std::vector<std::pair<std::string, struct anet_tensor *>> tensors_by_name;

    // for keeping track of associated LoRA adapters
    std::unordered_set<lm_adapter_lora *> loras;

    // which tensors can be prefetched - driven by TENSOR_READ_LAZY
    std::unordered_set<const anet_tensor *> can_prefetch;

    // statically allocated context for assigning
    struct lm_meta_device_get_split_state_userdata get_split_state_ud;

    int64_t t_load_us  = 0;
    int64_t t_start_us = 0;

    explicit lm_model(const lm_model_params & params);
    virtual ~lm_model();

    std::string arch_name() const;
    std::string type_name() const;

    std::string desc() const;

    lm_ftype ftype() const;

    size_t size() const; // file size
    size_t n_tensors() const;
    size_t n_devices() const;
    const float * tensor_split() const;

    uint32_t n_gpu_layers() const;
    lm_split_mode split_mode() const;
    lm_load_mode  load_mode()  const;
    bool no_alloc() const;
    bool no_host()  const;

    std::map<anet_backend_buffer_type_t, size_t> memory_breakdown() const;

    // what the model holds in host memory beside its buffers, the vocabulary above all
    size_t host_size() const;

    // part of the host memory in memory_breakdown that is read on demand from the mapped file, whatever the load mode
    size_t lazy_size() const;

    // total number of parameters in the model
    uint64_t n_elements() const;

    void print_info() const;

    anet_backend_dev_t dev_layer(int il) const;
    anet_backend_dev_t dev_output() const;

    anet_backend_buffer_type_t select_buft(int il) const;

    bool has_tensor_overrides() const;

    const struct anet_tensor * get_tensor(const char * name) const;

    // the RoPE of a layer, used by both the model graph and the K-shift
    virtual lm_rope_params get_rope_params(const lm_cparams & cparams, int il) const;

    // same, for the keys of the lightning indexer
    virtual lm_rope_params get_rope_params_indexer(const lm_cparams & cparams, int il) const;

    // the YaRN attention factor before the anet cancellation and rope_attn_factor multiplier
    // models override it to interpret legacy GGUF rope.scaling.* keys
    virtual float get_yarn_attn_factor(const lm_cparams & cparams) const;

    float get_rope_freq_base (const lm_cparams & cparams, int il) const;
    float get_rope_freq_scale(const lm_cparams & cparams, int il) const;

    anet_tensor * get_rope_factors(const lm_cparams & cparams, int il) const;

    // the memory of a context, nullptr when the model keeps nothing between batches
    // the default is a recurrent, hybrid or attention memory, with the layers from get_memory_layers()
    virtual lm_memory_i * create_memory(const lm_memory_params & params, const lm_cparams & cparams) const;

    // the layers kept by each part of the default memory
    struct memory_layers {
        lm_memory_i::layer_filter_cb attn;  // attention KV cache
        lm_memory_i::layer_filter_cb recr;  // recurrent state of hybrid models
        lm_memory_i::layer_filter_cb idx;   // indexer key cache of hybrid models, with use_idx
        lm_memory_i::layer_reuse_cb  reuse; // layers that read the KV cache of another layer
        lm_memory_i::layer_share_cb  share; // layers that read the KV cache of cparams.ctx_other

        bool use_idx = false; // hybrid models: lm_memory_hybrid_idx, also when idx is null
    };

    virtual memory_layers get_memory_layers(const lm_memory_params & params, const lm_cparams & cparams) const;

    // graph size budget: max graph nodes per model tensor
    virtual uint32_t graph_nodes_per_tensor() const { return 8; }

    // apply Hadamard transform to the lightning indexer keys
    virtual bool lid_k_hdmd() const { return false; }

    anet_cgraph * build_graph(const llm_graph_params & params) const;

    virtual void load_stats  (lm_model_loader & ml) = 0;
    virtual void load_hparams(lm_model_loader & ml) = 0;
    virtual void load_vocab  (lm_model_loader & ml) = 0;
    virtual bool load_tensors(lm_model_loader & ml) = 0; // returns false if cancelled by progress_callback

    // model must define these
    virtual void load_arch_hparams(lm_model_loader & ml) = 0;
    virtual void load_arch_tensors(lm_model_loader & ml) = 0;
    virtual std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const = 0;

    // optional, runs after the scale pass
    virtual void post_arch_tensors(lm_model_loader &) {}

protected:
    // attention KV cache of the default memory, with SWA when the model uses it
    lm_memory_i * create_memory_attn(const lm_memory_params & params, const lm_cparams & cparams, const memory_layers & layers) const;

    // attention and recurrent layers of the trunk of a hybrid model, without the NextN block
    memory_layers get_memory_layers_trunk() const;

    lm_model_params params;

    struct impl;
    std::unique_ptr<impl> pimpl;
};

lm_model * lm_model_create(llm_arch arch, const lm_model_params & params);
lm_model * lm_model_create(lm_model_loader & ml, const lm_model_params & params);

// model must inherit from this
struct lm_model_base : public lm_model {
    friend struct lm_model;

    lm_model * model;
    lm_model_loader * ml = nullptr;
    const LLM_TN tn;

    // lm_model_loader is not yet defined at this point, so we will set it after construction
    const int TENSOR_DUPLICATED;
    const int TENSOR_NOT_REQUIRED;
    const int TENSOR_SKIP;
    const int TENSOR_SKIP_IF_VIRTUAL;
    const int TENSOR_ALLOW_RESHAPE;
    const int TENSOR_READ_LAZY;
    const int TENSOR_NO_SCALE;

    explicit lm_model_base(const lm_model_params & params);
    virtual ~lm_model_base() = default;

    anet_tensor * create_tensor(lm_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // convenience overload of create_tensor that doesn't require lm_model_loader
    anet_tensor * create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // helper: try merged gate_up_exps first, fall back to separate gate and up
    void create_tensor_gate_up_exps(lm_layer & layer, int bid, int64_t n_embd_,
                int64_t n_ff_, int64_t n_expert_, int flags);

    // helper: try to load merged qkv first, fall back to separate q, k, v
    void create_tensor_qkv(lm_layer & layer, int bid,
                int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
                int flags);

    // helper: tensor flags for a file that holds the trunk, the NextN layers, or both
    struct nextn_flags_t {
        int trunk; // TENSOR_NOT_REQUIRED when the file holds only the NextN layers
        int mtp;   // TENSOR_NOT_REQUIRED when the file holds only the trunk, TENSOR_SKIP when MTP is not loaded
    };
    nextn_flags_t nextn_flags(lm_model_loader & ml, llm_tensor trunk_probe = LLM_TENSOR_ATTN_NORM) const;

    // helper: read the prism.hadamard metadata and record which weights are folded
    void load_hparams_hadamard(lm_model_loader & ml);

    // helper: make the prism.hadamard rotation and sign tensors for the folded weights
    void load_tensors_hadamard();

    // helper: read the SWA pattern as one flag per layer, or as a period expanded by set_swa_pattern
    void load_swa_pattern(lm_model_loader & ml, uint32_t n_pattern, bool dense_first = false);

    void load_stats  (lm_model_loader & ml) override;
    void load_hparams(lm_model_loader & ml) override;
    void load_vocab  (lm_model_loader & ml) override;
    bool load_tensors(lm_model_loader & ml) override;
    void load_prec_policy(lm_model_loader & ml);

    // model must define these
    void load_arch_hparams(lm_model_loader & ml) override = 0;
    void load_arch_tensors(lm_model_loader & ml) override = 0;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override = 0;
};

const char * llm_type_name(llm_type type);

// convenience macro for loading local variables for load_tensors() in lm_model_base
// note: cast to int64_t since we will use these for the tensor dimensions
#define LM_LOAD_LOCALS \
    const int     n_layer        = hparams.n_layer();        ANET_UNUSED(n_layer); \
    const int     n_layer_all    = hparams.n_layer_all;      ANET_UNUSED(n_layer_all); \
    const int     n_layer_nextn  = hparams.n_layer_nextn;    ANET_UNUSED(n_layer_nextn); \
    const int64_t n_head         = hparams.n_head();         ANET_UNUSED(n_head); \
    const int64_t n_head_kv      = hparams.n_head_kv();      ANET_UNUSED(n_head_kv); \
    const int64_t n_embd         = hparams.n_embd;           ANET_UNUSED(n_embd); \
    const int64_t n_embd_k_gqa   = hparams.n_embd_k_gqa();   ANET_UNUSED(n_embd_k_gqa); \
    const int64_t n_embd_v_gqa   = hparams.n_embd_v_gqa();   ANET_UNUSED(n_embd_v_gqa); \
    const int64_t n_embd_head_k  = hparams.n_embd_head_k();  ANET_UNUSED(n_embd_head_k); \
    const int64_t n_embd_head_v  = hparams.n_embd_head_v();  ANET_UNUSED(n_embd_head_v); \
    const int64_t n_ff           = hparams.n_ff();           ANET_UNUSED(n_ff); \
    const int64_t n_embd_gqa     = n_embd_v_gqa;             ANET_UNUSED(n_embd_gqa); \
    const int64_t n_vocab        = vocab.n_tokens();         ANET_UNUSED(n_vocab); \
    const int64_t n_token_types  = vocab.n_token_types();    ANET_UNUSED(n_token_types); \
    const int64_t n_rot          = hparams.n_rot();          ANET_UNUSED(n_rot); \
    const int64_t n_expert       = hparams.n_expert;         ANET_UNUSED(n_expert); \
    const int64_t n_expert_used  = hparams.n_expert_used();  ANET_UNUSED(n_expert_used); \
    const int64_t n_ctx_train    = hparams.n_ctx_train;      ANET_UNUSED(n_ctx_train);

// For internal test use
// TODO: remove
const std::vector<std::pair<std::string, anet_tensor *>> & lm_internal_get_tensor_map(const lm_model * model);
