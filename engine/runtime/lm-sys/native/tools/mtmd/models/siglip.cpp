#include "models.h"

anet_cgraph * mtmd_graph_siglip::build() {
    anet_tensor * inp = build_inp();

    anet_tensor * learned_pos_embd = model.position_embeddings;
    if (proj_type == PROJECTOR_TYPE_LFM2 || proj_type == PROJECTOR_TYPE_D1OMNI_V || proj_type == PROJECTOR_TYPE_PHI4) {
        learned_pos_embd = resize_position_embeddings();
    }

    anet_tensor * cur = build_vit(
                            inp, n_patches,
                            NORM_TYPE_NORMAL,
                            hparams.ffn_op,
                            learned_pos_embd,
                            nullptr);

    if (proj_type == PROJECTOR_TYPE_GEMMA3) {
        const int batch_size = 1;
        ANET_ASSERT(n_patches_x == n_patches_y);
        const int patches_per_image = n_patches_x;
        const int kernel_size = hparams.n_merge;

        cur = anet_transpose(ctx0, cur);
        cur = anet_cont_4d(ctx0, cur, patches_per_image, patches_per_image, n_embd, batch_size);

        // doing a pool2d to reduce the number of output tokens
        cur = anet_pool_2d(ctx0, cur, ANET_OP_POOL_AVG, kernel_size, kernel_size, kernel_size, kernel_size, 0, 0);
        cur = anet_reshape_3d(ctx0, cur, cur->ne[0] * cur->ne[0], n_embd, batch_size);
        cur = anet_cont(ctx0, anet_transpose(ctx0, cur));

        // apply norm before projection
        cur = anet_rms_norm(ctx0, cur, eps);
        cur = anet_mul(ctx0, cur, model.mm_soft_emb_norm_w);

        // apply projection
        cur = anet_mul_mat(ctx0,
            anet_cont(ctx0, anet_transpose(ctx0, model.mm_input_proj_w)),
            cur);

    } else if (proj_type == PROJECTOR_TYPE_IDEFICS3) {
        // pixel_shuffle
        const int scale_factor = model.hparams.n_merge;
        cur = build_patch_merge_permute(cur, scale_factor);
        cur = build_mm(model.mm_fc_w, cur);

    } else if (proj_type == PROJECTOR_TYPE_COHERE2V) {
        // tiles are square, so the pixel shuffle is the same as Idefics3
        cur = build_patch_merge_permute(cur, model.hparams.n_merge);
        cur = build_mm(model.mm_1_w, cur);
        cur = anet_add(ctx0, cur, model.mm_1_b);
        // linear_1 output is [x, gate], HF computes silu(gate) * x
        cur = anet_swiglu_swapped(ctx0, cur);
        cur = build_mm(model.mm_2_w, cur);
        cur = anet_add(ctx0, cur, model.mm_2_b);

    } else if (proj_type == PROJECTOR_TYPE_LFM2 || proj_type == PROJECTOR_TYPE_D1OMNI_V) {
        // pixel unshuffle block
        const int scale_factor = model.hparams.n_merge;
        cur = build_patch_merge_permute(cur, scale_factor);

        // projection, in LFM2-VL input norm is optional
        if (model.mm_input_norm_w) {
            cur = anet_norm(ctx0, cur, 1e-5); // default nn.LayerNorm
            cur = anet_mul(ctx0, cur, model.mm_input_norm_w);
        }

        if (model.mm_input_norm_b) {
            cur = anet_add(ctx0, cur, model.mm_input_norm_b);
        }

        // d1-omni uses the exact gelu in the projector
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            proj_type == PROJECTOR_TYPE_D1OMNI_V ? FFN_GELU_ERF : FFN_GELU,
            -1);

    } else if (proj_type == PROJECTOR_TYPE_JANUS_PRO) {
        cur = build_ffn(cur,
            model.mm_0_w, model.mm_0_b,
            nullptr, nullptr,
            model.mm_1_w, model.mm_1_b,
            hparams.ffn_op,
            -1);

    } else if (proj_type == PROJECTOR_TYPE_PHI4) {
        cur = build_ffn(cur,
            model.mm_0_w, model.mm_0_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU,
            -1);

    } else {
        ANET_ABORT("SigLIP: Unsupported projector type");
    }

    // build the graph
    anet_build_forward_expand(gf, cur);

    return gf;
}
