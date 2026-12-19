#pragma once

#include "anet.h"
#include "anet-cpp.h"
#include "clip.h"
#include "clip-impl.h"
#include "clip-model.h"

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

struct clip_graph {
    const clip_model & model;
    const clip_hparams & hparams;
    projector_type proj_type;

    const clip_image_f32 & img; // for backward compat
    const clip_image_f32_batch * img_batch = nullptr;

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
    const clip_flash_attn_type flash_attn_type;

    // TODO [QWEN_VIDEO]: improve this in the future
    int n_batch = 1;

    anet_context_ptr ctx0_ptr;
    anet_context * ctx0;
    anet_cgraph * gf;

    clip_graph(clip_ctx * ctx, const clip_image_f32 & img);

    virtual ~clip_graph() = default;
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

    const clip_image_f32 & get_img(size_t idx) const {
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
                std::function<anet_tensor *(anet_tensor *, const clip_layer &)> add_pos,
                const build_vit_opts & opts = {});

    // build the input after conv2d (inp_raw --> patches)
    // returns tensor with shape [n_embd, n_patches]
    anet_tensor * build_inp();

    anet_tensor * build_inp_raw(int channels = 3);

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

    // implementation of the 2D RoPE without adding a new op in anet
    // this is not efficient (use double the memory), but works on all backends
    // TODO: there was a more efficient which relies on anet_view and anet_rope_ext_inplace, but the rope inplace does not work well with non-contiguous tensors ; we should fix that and return to the in-place version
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
};
