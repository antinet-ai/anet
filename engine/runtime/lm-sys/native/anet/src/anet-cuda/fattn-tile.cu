#include "common.cuh"
#include "fattn-tile.cuh"

void anet_cuda_flash_attn_ext_tile(anet_backend_cuda_context & ctx, anet_tensor * dst) {
    const anet_tensor * K = dst->src[1];
    const anet_tensor * V = dst->src[2];
    switch (K->ne[0]) {
        case  40: {
            ANET_ASSERT(V->ne[0] == K->ne[0]);
            anet_cuda_flash_attn_ext_tile_case< 40,  40>(ctx, dst);
        } break;
        case  64: {
            ANET_ASSERT(V->ne[0] == K->ne[0]);
            anet_cuda_flash_attn_ext_tile_case< 64,  64>(ctx, dst);
        } break;
        case  72: {
            ANET_ASSERT(V->ne[0] == K->ne[0]);
            anet_cuda_flash_attn_ext_tile_case< 72,  72>(ctx, dst);
        } break;
        case  80: {
            ANET_ASSERT(V->ne[0] == K->ne[0]);
            anet_cuda_flash_attn_ext_tile_case< 80,  80>(ctx, dst);
        } break;
        case  96: {
            ANET_ASSERT(V->ne[0] == K->ne[0]);
            anet_cuda_flash_attn_ext_tile_case< 96,  96>(ctx, dst);
        } break;
        case 112: {
            ANET_ASSERT(V->ne[0] == K->ne[0]);
            anet_cuda_flash_attn_ext_tile_case<112, 112>(ctx, dst);
        } break;
        case 128: {
            ANET_ASSERT(V->ne[0] == K->ne[0]);
            anet_cuda_flash_attn_ext_tile_case<128, 128>(ctx, dst);
        } break;
        case 192: {
            ANET_ASSERT(V->ne[0] == 128);
            anet_cuda_flash_attn_ext_tile_case<192, 128>(ctx, dst);
        } break;
        case 256: {
            ANET_ASSERT(V->ne[0] == K->ne[0]);
            anet_cuda_flash_attn_ext_tile_case<256, 256>(ctx, dst);
        } break;
        case 320: {
            ANET_ASSERT(V->ne[0] == 256);
            anet_cuda_flash_attn_ext_tile_case<320, 256>(ctx, dst);
        } break;
        case 512: {
            ANET_ASSERT(V->ne[0] == K->ne[0]);
            anet_cuda_flash_attn_ext_tile_case<512, 512>(ctx, dst);
        } break;
        case 576: {
            ANET_ASSERT(V->ne[0] == 512);
            anet_cuda_flash_attn_ext_tile_case<576, 512>(ctx, dst);
        } break;
        default: {
            ANET_ABORT("Unsupported head size");
        } break;
    }
}
