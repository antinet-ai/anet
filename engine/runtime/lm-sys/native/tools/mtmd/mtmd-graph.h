#pragma once

#include "anet.h"
#include "anet-cpp.h"
#include "mtmd-subcontext.h"
#include "mtmd-impl.h"
#include "mtmd-model.h"

#include <vector>
#include <functional>

#define DEFAULT_INTERPOLATION_MODE (ANET_SCALE_MODE_BILINEAR | ANET_SCALE_FLAG_ANTIALIAS)

struct build_vit_opts {
    anet_tensor * attn_mask = nullptr;
    // TODO @ngxson : merge attn_mask and attn_mask_layers into one call
    std::vector<anet_tensor *> attn_mask_layers; // one per layer

    // hook at layer output embeddings
    std::function<void(anet_tensor * cur, int il)> callback_layer_out = nullptr;

    // whether to skip the automatic post-layernorm (model.post_ln_w) applied at the end
    bool skip_post_ln = false;
};

struct mtmd_graph {
    const mtmd_model & model;
    const mtmd_hparams & hparams;
    projector_type proj_type;

    const mtmd_image_f32 & img; // for backward compat
    const mtmd_image_f32_batch * img_batch = nullptr;

    const int patch_size;
    const int n_patches_x;
    const int n_patches_y;
    const int n_patches;
    const int n_embd;
    const int n_head;
    const int n_head_kv;
    const int d_head;
    const int n_layer;
    const int n_mmproj_embd;
    const float eps;
    float kq_scale; // TODO: maybe move this to hparams
    const mtmd_flash_attn_type flash_attn_type;

    // TODO [QWEN_VIDEO]: improve this in the future
    int n_batch = 1;

    anet_context_ptr ctx0_ptr;
    anet_context * ctx0;
    anet_cgraph * gf;

    mtmd_graph(mtmd_subcontext * ctx, const mtmd_image_f32 & img);

    // build sub-graph, reuse buf from parent
    mtmd_graph(const mtmd_graph & parent);

    virtual ~mtmd_graph() = default;
    virtual anet_cgraph * build() = 0;

    // wrapper around anet_mul_mat, allow hooking (e.g. LoRA, clamping) depending on the model
    // tensor w should be the weight matrix, and tensor x should be the input
    virtual anet_tensor * build_mm(anet_tensor * w, anet_tensor * x) const;
    // TODO: build_mm(w, b, x) to support bias

    virtual bool support_batch() const {
        return false;
    }

    //
    // utility functions
    //
    void cb(anet_tensor * cur0, const char * name, int il) const;

    const mtmd_image_f32 & get_img(size_t idx) const {
        ANET_ASSERT(img_batch);
        ANET_ASSERT(idx < img_batch->entries.size());
        return img_batch->entries[idx];
    }

    // siglip2 naflex
    anet_tensor * resize_position_embeddings(uint32_t interpolation_mode = DEFAULT_INTERPOLATION_MODE);

    // build vision transformer (ViT) cgraph
    // this function should cover most of the models
    // if your model has specific features, you should probably duplicate this function
    anet_tensor * build_vit(
                anet_tensor * inp,
                int64_t n_pos,
                norm_type norm_t,
                ffn_op_type ffn_t,
                anet_tensor * learned_pos_embd,
                std::function<anet_tensor *(anet_tensor *, const mtmd_layer &)> add_pos,
                const build_vit_opts & opts = {});

    // build the input after conv2d (inp_raw --> patches)
    // returns tensor with shape [n_embd, n_patches]
    anet_tensor * build_inp();

    anet_tensor * build_inp_raw(int channels = 3);

    // qwen-vl style temporal merge, handles n_batch == 1 (image) or n_batch == 2 (2 video frames)
    // requires patch_embeddings_0 and patch_embeddings_1; returns tensor with shape [w, h, n_embd, 1]
    anet_tensor * build_inp_temporal_merge();

    // f16 if flash attn is enabled, set it with set_input_attn_mask()
    // idx is only needed when the graph has more than one mask
    anet_tensor * build_inp_attn_mask(int64_t n_kv, int64_t n_q, int idx = 0);

    anet_tensor * build_norm(
            anet_tensor * cur,
            anet_tensor * mw,
            anet_tensor * mb,
            norm_type type,
            float norm_eps,
            int il) const;

    anet_tensor * build_ffn(
            anet_tensor * cur,
            anet_tensor * up,
            anet_tensor * up_b,
            anet_tensor * gate,
            anet_tensor * gate_b,
            anet_tensor * down,
            anet_tensor * down_b,
            ffn_op_type type_op,
            int il) const;

    anet_tensor * build_moe_ffn(
            anet_tensor * cur,
            const mtmd_layer & layer,
            ffn_op_type type_op,
            int il) const;

    anet_tensor * build_attn(
            anet_tensor * wo,
            anet_tensor * wo_b,
            anet_tensor * q_cur,
            anet_tensor * k_cur,
            anet_tensor * v_cur,
            anet_tensor * kq_mask,
            float kq_scale,
            int il,
            anet_tensor * sinks = nullptr) const;

    // implementation of the 2D RoPE using two anet_rope_ext calls
    //
    // unlike ANET_ROPE_TYPE_VISION which forces NEOX ordering, this rotates adjacent pairs (normal ordering)
    //
    // example:
    //  given a single head with size = 8 --> [00000000]
    //  dims [0, 4) rotate with pos_a, dims [4, 8) rotate with pos_b --> [aaaabbbb]
    //  interleave_freq = false --> both halves use the same inv_freq set (like ANET_ROPE_TYPE_VISION)
    //  interleave_freq = true  --> first half uses even inv_freq, second half uses odd inv_freq (used by pixtral)
    anet_tensor * build_rope_2d(
        anet_context * ctx0,
        anet_tensor * cur,
        anet_tensor * pos_a, // first half
        anet_tensor * pos_b, // second half
        const float freq_base,
        const bool interleave_freq
    );

    // aka pixel_shuffle / pixel_unshuffle / patch_merger (Kimi-VL)
    // support dynamic resolution
    anet_tensor * build_patch_merge_permute(anet_tensor * cur, int scale_factor);

    // Generic function to stack frames for audio processing
    // Abstracts out the StackAudioFrames logic used by ultravox
    anet_tensor * build_stack(anet_tensor * cur, int32_t stack_factor, int32_t n_embed);

    // append the separators of img.suffix_type after the image tokens
    anet_tensor * build_suffix(anet_tensor * cur);
};

static inline std::string get_attn_mask_name(int idx) {
    return idx == 0 ? "attn_mask" : "attn_mask_" + std::to_string(idx);
}

// create the graph builder of the subcontext's projector, params is only needed by encode()
std::unique_ptr<mtmd_graph> mtmd_get_graph_builder(mtmd_subcontext * ctx, const mtmd_image_f32_batch & imgs,
                                                   const mtmd_subctx_encode_params * params = nullptr);
