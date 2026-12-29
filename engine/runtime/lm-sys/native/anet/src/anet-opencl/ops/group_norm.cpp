#include "../cl-common.h"
#include "../ops.h"

void anet_cl_load_kernels_group_norm(anet_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    // group_norm
    {
#ifdef ANET_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "group_norm.cl.h"
        };
#else
        const std::string kernel_src = read_file("group_norm.cl");
#endif
        cl_program prog = nullptr;

        CL_CHECK((backend_ctx->group_norm.kernel_group_norm         = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 1, "kernel_group_norm", &err), err));
        CL_CHECK((backend_ctx->group_norm.kernel_group_norm_mul_add = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 2, "kernel_group_norm_mul_add", &err), err));
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
        ANET_LOG_CONT(".");
    }
}

void anet_opencl_op_group_norm_fused(anet_backend_t backend, anet_tensor * gn_tensor, anet_tensor * mul_tensor, anet_tensor * add_tensor) {
    ANET_ASSERT(gn_tensor && mul_tensor && add_tensor);

    const anet_tensor * src0 = gn_tensor->src[0];
    const anet_tensor * src1 = mul_tensor->src[0] == gn_tensor ? mul_tensor->src[1] : mul_tensor->src[0];
    const anet_tensor * src2 = add_tensor->src[0] == mul_tensor ? add_tensor->src[1] : add_tensor->src[0];
    const anet_tensor * dst = add_tensor;

    anet_tensor_extra_cl * extra0 = (anet_tensor_extra_cl *)src0->extra;
    anet_tensor_extra_cl * extra1 = (anet_tensor_extra_cl *)src1->extra;
    anet_tensor_extra_cl * extra2 = (anet_tensor_extra_cl *)src2->extra;
    anet_tensor_extra_cl * extrad = (anet_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offset2 = extra2->offset + src2->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    anet_backend_opencl_context *backend_ctx = (anet_backend_opencl_context *)backend->context;

    int groups;
    float eps;
    memcpy(&groups, gn_tensor->op_params, sizeof(int));
    memcpy(&eps, (char *)gn_tensor->op_params + sizeof(int), sizeof(float));

    cl_kernel kernel = backend_ctx->group_norm.kernel_group_norm_mul_add;
    int ne = src0->ne[0] * src0->ne[1] * src0->ne[2];
    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + groups - 1) / groups);

    size_t sgs = 64;
    if (backend_ctx->gpu_family == ADRENO) {
        sgs = 64;
    } else if (backend_ctx->gpu_family == INTEL) {
        sgs = 32;
    } else {
        ANET_ASSERT(false && "Unsupported GPU");
    }

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &extra2->data_device));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &offset2));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_mem), &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(int), &ne));
    CL_CHECK(clSetKernelArg(kernel, 9, sizeof(int), &group_size));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(float), &eps));

    // Rounding up the channels per group can leave empty groups.
    size_t lws[] = { sgs, 1, 1 };
    size_t gws[] = { CEIL_DIV((size_t) ne, group_size) * sgs, (size_t)src0->ne[3], 1 };

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, gws, lws, dst);
}

void anet_cl_group_norm(anet_backend_t backend, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst) {
    ANET_ASSERT(src0);
    ANET_ASSERT(src0->extra);
    ANET_ASSERT(dst);
    ANET_ASSERT(dst->extra);

    UNUSED(src1);

    anet_backend_opencl_context *backend_ctx = (anet_backend_opencl_context *)backend->context;

    anet_tensor_extra_cl * extra0 = (anet_tensor_extra_cl *)src0->extra;
    anet_tensor_extra_cl * extrad = (anet_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int32_t n_groups   = ((const int32_t *) dst->op_params)[0];
    int32_t group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + n_groups - 1) / n_groups);
    float   eps        = ((const float *) dst->op_params)[1];

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne = ne00*ne01*ne02;

    cl_kernel kernel = backend_ctx->group_norm.kernel_group_norm;

    size_t sgs = 64;
    if (backend_ctx->gpu_family == ADRENO) {
        sgs = 64;
    } else if (backend_ctx->gpu_family == INTEL) {
        sgs = 32;
    } else {
        ANET_ASSERT(false && "Unsupported GPU");
    }

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),      &ne));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &group_size));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(float),    &eps));

    size_t global_work_size[] = {CEIL_DIV((size_t) ne, group_size) * sgs, (size_t)src0->ne[3], 1};
    size_t local_work_size[] = {(size_t)sgs, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
