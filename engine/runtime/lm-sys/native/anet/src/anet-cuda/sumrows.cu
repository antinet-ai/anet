#include "common-context.cuh"
#include "common-launch.cuh"
#include "reduce_rows.cuh"
#include "sumrows.cuh"

void sum_rows_f32_cuda(const float * x, float * dst, const int ncols, const int nrows, cudaStream_t stream) {
    const int  id  = anet_cuda_get_device();
    const int  nsm = anet_cuda_info().devices[id].nsm;
    if (ncols <= CUDA_REDUCE_ROWS_SHORT_NCOLS) {
        const dim3 block_dims(256, 1, 1);
        const dim3 block_nums((nrows + 255) / 256, 1, 1);
        const anet_cuda_kernel_launch_params launch_params = anet_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        anet_cuda_kernel_launch(reduce_rows_f32_short</*norm=*/false>, launch_params, x, dst, ncols, (int64_t) nrows);
        return;
    }
    const dim3 block_nums(nrows, 1, 1);
    if ((nrows / nsm) < 2) {
        const dim3 block_dims(512, 1, 1);
        const anet_cuda_kernel_launch_params launch_params = anet_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        anet_cuda_kernel_launch(reduce_rows_f32</*norm=*/false>, launch_params, x, dst, ncols);
    } else {
        const dim3 block_dims(ncols < 1024 ? 32 : 128, 1, 1);
        const anet_cuda_kernel_launch_params launch_params = anet_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        anet_cuda_kernel_launch(reduce_rows_f32</*norm=*/false>, launch_params, x, dst, ncols);
    }
}

void anet_cuda_op_sum_rows(anet_backend_cuda_context & ctx, anet_tensor * dst) {
    const anet_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    ANET_ASSERT(src0->type == ANET_TYPE_F32);
    ANET_ASSERT( dst->type == ANET_TYPE_F32);
    ANET_ASSERT(anet_is_contiguous_rows(src0));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = anet_nrows(src0);

    if (anet_is_contiguous(src0)) {
        sum_rows_f32_cuda(src0_d, dst_d, ncols, nrows, stream);
        return;
    }

    const dim3 block_nums(nrows, 1, 1);

    const int id  = anet_cuda_get_device();
    const int nsm = anet_cuda_info().devices[id].nsm;
    dim3 block_dims;
    if ((nrows / nsm) < 2) {
        // Increase num threads to 512 for small nrows to better hide the latency
        block_dims = dim3(512, 1, 1);
    } else {
        // Enough active SMs to hide latency, use smaller blocks to allow better scheduling
        block_dims = dim3(ncols < 1024 ? 32 : 128, 1, 1);
    }
    const anet_cuda_kernel_launch_params launch_params = anet_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    const char * src0_d_bytes = (const char *) src0->data;
    anet_cuda_kernel_launch(reduce_rows_f32_strided</*norm=*/false>, launch_params, src0_d_bytes, dst_d, ncols,
            src0->ne[1], src0->ne[2], src0->nb[1], src0->nb[2], src0->nb[3]);
}
