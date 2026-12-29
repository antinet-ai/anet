#include "../cl-common.h"
#include "../ops.h"

void anet_cl_load_kernels_timestep_embedding(anet_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    // timestep_embedding
    {
#ifdef ANET_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "tsembd.cl.h"
        };
#else

        const std::string kernel_src = read_file("tsembd.cl");
#endif
        if (!kernel_src.empty()) {
            cl_program prog =
                build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
            CL_CHECK((backend_ctx->timestep_embedding.kernel_timestep_embedding = clCreateKernel(prog, "kernel_timestep_embedding", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            ANET_LOG_CONT(".");
        } else {
            ANET_LOG_WARN("anet_opencl: timestep_embedding kernel source not found or empty. This op will not be available.\n");
            backend_ctx->timestep_embedding.kernel_timestep_embedding = nullptr;
        }
    }
}

void anet_cl_timestep_embedding(anet_backend_t backend, const anet_tensor * src0, anet_tensor * dst) {
    ANET_ASSERT(src0);
    ANET_ASSERT(src0->extra);
    ANET_ASSERT(dst);
    ANET_ASSERT(dst->extra);
    ANET_ASSERT(src0->type == ANET_TYPE_F32);
    ANET_ASSERT(dst->type == ANET_TYPE_F32);

    anet_backend_opencl_context *backend_ctx = (anet_backend_opencl_context *)backend->context;

    if (backend_ctx->timestep_embedding.kernel_timestep_embedding == nullptr) {
        ANET_LOG_WARN("%s: timestep_embedding kernel not available, skipping OpenCL execution.\n", __func__);
        return;
    }

    anet_tensor_extra_cl * extra_src0 = (anet_tensor_extra_cl *)src0->extra;
    anet_tensor_extra_cl * extra_dst  = (anet_tensor_extra_cl *)dst->extra;

    cl_ulong off_src0 = extra_src0->offset + src0->view_offs;
    cl_ulong off_dst  = extra_dst->offset  + dst->view_offs;

    const int logical_dim = dst->op_params[0];
    const int max_period  = dst->op_params[1];
    const int dst_nb1_bytes = dst->nb[1];

    cl_kernel kernel = backend_ctx->timestep_embedding.kernel_timestep_embedding;

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),    &extra_src0->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong),  &off_src0));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),    &extra_dst->data_device));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong),  &off_dst));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),       &dst_nb1_bytes));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),       &logical_dim));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),       &max_period));

    size_t gws0 = (size_t)(((logical_dim + 1) / 2) + 1);

    size_t gws1 = (size_t)src0->ne[0];

    size_t global_work_size[] = {gws0, gws1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, NULL, dst);
}
