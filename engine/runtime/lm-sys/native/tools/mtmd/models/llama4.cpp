#include "models.h"

anet_cgraph * clip_graph_llama4::build() {
    ANET_ASSERT(model.class_embedding != nullptr);
    ANET_ASSERT(model.position_embeddings != nullptr);

    const int n_pos = n_patches + 1; // +1 for [CLS]

    // 2D input positions
    anet_tensor * pos_h = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos);
    anet_set_name(pos_h, "pos_h");
    anet_set_input(pos_h);

    anet_tensor * pos_w = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_pos);
    anet_set_name(pos_w, "pos_w");
    anet_set_input(pos_w);

    anet_tensor * inp = build_inp_raw();

    // Llama4UnfoldConvolution
    {
        anet_tensor * kernel = anet_reshape_4d(ctx0, model.patch_embeddings_0,
                                                patch_size, patch_size, 3, n_embd);
        inp = anet_im2col(ctx0, kernel, inp, patch_size, patch_size, 0, 0, 1, 1, true, inp->type);
        inp = build_mm(model.patch_embeddings_0, inp);
        inp = anet_reshape_2d(ctx0, inp, n_embd, n_patches);
        cb(inp, "patch_conv", -1);
    }

    // add CLS token
    inp = anet_concat(ctx0, inp, model.class_embedding, 1);

    // build ViT with 2D position embeddings
    auto add_pos = [&](anet_tensor * cur, const clip_layer &) {
        // first half is X axis and second half is Y axis
        return build_rope_2d(ctx0, cur, pos_w, pos_h, hparams.rope_theta, false);
    };
    anet_tensor * cur = build_vit(
                            inp, n_pos,
                            NORM_TYPE_NORMAL,
                            hparams.ffn_op,
                            model.position_embeddings,
                            add_pos);

    // remove CLS token
    cur = anet_view_2d(ctx0, cur,
        n_embd, n_patches,
        anet_row_size(cur->type, n_embd), 0);

    // pixel shuffle
    // based on Llama4VisionPixelShuffleMLP
    {
        const int scale_factor = model.hparams.n_merge;
        const int bsz = 1; // batch size, always 1 for now since we don't support batching
        ANET_ASSERT(scale_factor > 0);
        ANET_ASSERT(n_patches_x == n_patches_y); // llama4 only supports square images
        cur = anet_reshape_4d(ctx0, cur,
            n_embd * scale_factor,
            n_patches_x / scale_factor,
            n_patches_y,
            bsz);
        cur = anet_permute(ctx0, cur, 0, 2, 1, 3);
        cur = anet_cont_4d(ctx0, cur,
            n_embd * scale_factor * scale_factor,
            n_patches_x / scale_factor,
            n_patches_y / scale_factor,
            bsz);
        //cur = anet_permute(ctx0, cur, 0, 2, 1, 3);
        // flatten to 2D
        cur = anet_cont_2d(ctx0, cur,
            n_embd * scale_factor * scale_factor,
            n_patches / scale_factor / scale_factor);
        cb(cur, "pixel_shuffle", -1);
    }

    // based on Llama4VisionMLP2 (always uses GELU activation, no bias)
    {
        cur = build_mm(model.mm_model_mlp_1_w, cur);
        cur = anet_gelu(ctx0, cur);
        cur = build_mm(model.mm_model_mlp_2_w, cur);
        cur = anet_gelu(ctx0, cur);
        cb(cur, "adapter_mlp", -1);
    }

    // Llama4MultiModalProjector
    cur = build_mm(model.mm_model_proj, cur);
    cb(cur, "projected", -1);

    // build the graph
    anet_build_forward_expand(gf, cur);

    return gf;
}
