#include "models.h"

anet_cgraph * mtmd_graph_deepseekocr2::build() {
    ANET_ASSERT(hparams.n_head_kv > 0);
    ANET_ASSERT(n_head % hparams.n_head_kv == 0);

    // patch embedding
    anet_tensor * inp_raw = build_inp_raw();

    anet_tensor * sam_out = build_sam(inp_raw);

    anet_tensor * qwen2_out;
    // Building Qwen2 encoder
    {
        anet_tensor * inp;

        // H*W, C, B
        inp = anet_reshape_3d(ctx0, sam_out, sam_out->ne[0] * sam_out->ne[1], sam_out->ne[2], sam_out->ne[3]);
        inp = anet_cont(ctx0, anet_permute(ctx0, inp, 1, 0, 2, 3)); // C, H*W, B

        auto num_image_tokens = inp->ne[1]; // H*W
        ANET_ASSERT(num_image_tokens == 144 || num_image_tokens == 256);

        // query based on numbers of image tokens (in SAM output)
        // 16x16 -> query_1024 (1024x1024 images)
        // 12x12 -> query_768 (768x768 images)

        anet_tensor * query_embed = model.resample_query_1024;
        int           num_queries = 256;

        if (num_image_tokens == 144) {
            query_embed = model.resample_query_768;
            num_queries = 144;
        }

        // repeat the query embedding per batch item, then append: (C, num_image_tokens + num_queries, B)
        query_embed = anet_cast(ctx0, query_embed, inp->type);
        query_embed = anet_repeat_4d(ctx0, query_embed, query_embed->ne[0], num_queries, inp->ne[2], 1);
        inp = anet_concat(ctx0, inp, query_embed, 1);

        auto seq_len = inp->ne[1];

        // qwen2 encoder attention mask
        anet_tensor * attn_mask = build_inp_attn_mask(seq_len, seq_len);

        anet_tensor * inp_pos = anet_cast(ctx0, anet_arange(ctx0, 0, seq_len, 1), ANET_TYPE_I32);

        auto add_rope = [&](anet_tensor * x, const mtmd_layer &) {
            return anet_rope_ext(ctx0, x, inp_pos, nullptr, d_head,
                                 ANET_ROPE_TYPE_NEOX, 131072, 1000000, 1, 0, 1, 0, 0);
        };

        build_vit_opts vit_opts;
        vit_opts.attn_mask = attn_mask;

        // build_vit applies model.post_ln_w internally; do not re-apply
        anet_tensor * cur = build_vit(inp, seq_len, NORM_TYPE_RMS, FFN_SILU,
                                      /* learned_pos_embd */ nullptr, add_rope, vit_opts);

        cur = anet_cont(ctx0,
                        anet_view_3d(ctx0, cur, cur->ne[0], num_queries, cur->ne[2], cur->nb[1], cur->nb[2],
                                     cur->nb[1] * (cur->ne[1] - num_queries))); // only take query tokens for output

        anet_build_forward_expand(gf, cur);
        qwen2_out = cur;
    }

    anet_tensor * cur;

    cur = anet_mul_mat(ctx0, model.mm_fc_w, qwen2_out);
    cur = anet_add(ctx0, cur, model.mm_fc_b);

    // view_seperator only after the global view
    if (img.add_viewsep) {
        anet_tensor * vs = anet_repeat_4d(ctx0, model.view_seperator, model.view_seperator->ne[0], 1, cur->ne[2], 1);
        cur = anet_concat(ctx0, cur, vs, 1); // (n_dim, 257, n_batch)
    }

    cb(cur, "dsocr2_output", -1);

    anet_build_forward_expand(gf, cur);
    return gf;
}
