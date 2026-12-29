#include "models.h"

anet_cgraph * mtmd_graph_step3vl::build() {
    ANET_ASSERT(model.class_embedding == nullptr);
    ANET_ASSERT(model.patch_embeddings_0 != nullptr);
    ANET_ASSERT(model.position_embeddings != nullptr);

    norm_type norm_t = NORM_TYPE_NORMAL;

    anet_tensor * pos_h = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_patches);
    anet_set_name(pos_h, "pos_h");
    anet_set_input(pos_h);

    anet_tensor * pos_w = anet_new_tensor_1d(ctx0, ANET_TYPE_I32, n_patches);
    anet_set_name(pos_w, "pos_w");
    anet_set_input(pos_w);

    anet_tensor * inp = build_inp();
    anet_tensor * learned_pos_embd = resize_position_embeddings();

    auto add_pos = [&](anet_tensor * cur, const mtmd_layer &) {
        return build_rope_2d(ctx0, cur, pos_w, pos_h, hparams.rope_theta, false);
    };

    auto add_spatial_bias = [&](anet_tensor * cur, anet_tensor * bias) {
        if (bias == nullptr) {
            return cur;
        }

        const int64_t width    = cur->ne[0];
        const int64_t height   = cur->ne[1];
        const int64_t channels = cur->ne[2];

        cur = anet_reshape_2d(ctx0, cur, width * height, channels);
        cur = anet_cont(ctx0, anet_transpose(ctx0, cur));
        cur = anet_add(ctx0, cur, bias);
        cur = anet_cont(ctx0, anet_transpose(ctx0, cur));
        cur = anet_reshape_3d(ctx0, cur, width, height, channels);

        return cur;
    };

    anet_tensor * cur = build_vit(
        inp,
        n_patches,
        norm_t,
        hparams.ffn_op,
        learned_pos_embd,
        add_pos);
    cb(cur, "vit_out", -1);

    // [n_embd, n_patches] -> [w, h, n_embd] for spatial downsampling convolutions.
    cur = anet_permute(ctx0, cur, 1, 0, 2, 3);
    cur = anet_cont_3d(ctx0, cur, n_patches_x, n_patches_y, n_embd);

    // First downsampler: Conv2d(1536 -> 3072, k=3, s=2, p=1)
    cur = anet_conv_2d(ctx0, model.mm_0_w, cur, 2, 2, 1, 1, 1, 1);
    cur = add_spatial_bias(cur, model.mm_0_b);
    cb(cur, "downsample_0", -1);

    // Second downsampler: Conv2d(3072 -> 6144, k=3, s=2, p=1)
    cur = anet_conv_2d(ctx0, model.mm_1_w, cur, 2, 2, 1, 1, 1, 1);
    cur = add_spatial_bias(cur, model.mm_1_b);
    cb(cur, "downsample_1", -1);

    // [w, h, c] -> [c, w*h]
    {
        const int64_t w = cur->ne[0];
        const int64_t h = cur->ne[1];
        cur = anet_reshape_3d(ctx0, cur, w * h, cur->ne[2], cur->ne[3]);
        cur = anet_cont(ctx0, anet_permute(ctx0, cur, 1, 0, 2, 3));
    }
    cb(cur, "downsample_flatten", -1);

    // Final projector: Linear(6144 -> projection_dim)
    cur = anet_mul_mat(ctx0, model.mm_model_proj, cur);
    cb(cur, "projector_out", -1);

    anet_build_forward_expand(gf, cur);
    return gf;
}
