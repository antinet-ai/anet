#include "../cl-common.h"
#include "../ops.h"

void anet_cl_load_kernels_argmax(anet_backend_opencl_context * backend_ctx) {
    auto opencl_c_std =
        std::string("CL") + std::to_string(backend_ctx->opencl_c_version.major) + "." + std::to_string(backend_ctx->opencl_c_version.minor);
    std::string compile_opts = std::string("-cl-std=") + opencl_c_std;

    if (!backend_ctx->kernels_loaded_argmax) {
        cl_int err;
#ifdef ANET_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "argmax.cl.h"
        };
#else
        const std::string kernel_src = read_file("argmax.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->argmax.kernel_argmax_f32_i32 = clCreateKernel(prog, "kernel_argmax_f32_i32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        backend_ctx->kernels_loaded_argmax = true;
    }
}

void anet_cl_argmax(anet_backend_t backend, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst) {
    ANET_ASSERT(src0);
    ANET_ASSERT(src0->extra);
    ANET_ASSERT(dst);
    ANET_ASSERT(dst->extra);
    ANET_UNUSED(src1);

    ANET_ASSERT(src0->type == ANET_TYPE_F32);
    ANET_ASSERT(dst->type == ANET_TYPE_I32);
    ANET_ASSERT(anet_is_contiguous(src0));
    ANET_ASSERT(anet_is_contiguous(dst));

    anet_backend_opencl_context * backend_ctx = (anet_backend_opencl_context *) backend->context;
    anet_tensor_extra_cl * extra0 = (anet_tensor_extra_cl *) src0->extra;
    anet_tensor_extra_cl * extrad = (anet_tensor_extra_cl *) dst->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int ne00 = src0->ne[0];
    const int nrows = anet_nrows(src0);
    constexpr int nth = 64;

    cl_kernel kernel = backend_ctx->argmax.kernel_argmax_f32_i32;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &nrows));

    size_t global_work_size[] = { (size_t) nth, (size_t) CEIL_DIV(nrows, 2), 1 };
    size_t local_work_size[] = { (size_t) nth, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
