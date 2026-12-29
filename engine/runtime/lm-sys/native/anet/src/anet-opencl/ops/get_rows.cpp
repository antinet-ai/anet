#include "../cl-common.h"
#include "../ops.h"

void anet_cl_load_kernels_get_rows(anet_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    // get_rows
    {
#ifdef ANET_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "get_rows.cl.h"
        };
#else
        const std::string kernel_src = read_file("get_rows.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->get_rows.kernel_get_rows_f32  = clCreateKernel(prog, "kernel_get_rows_f32", &err), err));
        CL_CHECK((backend_ctx->get_rows.kernel_get_rows_i32  = clCreateKernel(prog, "kernel_get_rows_i32", &err), err));
        CL_CHECK((backend_ctx->get_rows.kernel_get_rows_f16  = clCreateKernel(prog, "kernel_get_rows_f16", &err), err));
        CL_CHECK((backend_ctx->get_rows.kernel_get_rows_q4_0 = clCreateKernel(prog, "kernel_get_rows_q4_0", &err), err));
        CL_CHECK((backend_ctx->get_rows.kernel_get_rows_q8_0 = clCreateKernel(prog, "kernel_get_rows_q8_0", &err), err));
        CL_CHECK((backend_ctx->get_rows.kernel_get_rows_q8_0_soa = clCreateKernel(prog, "kernel_get_rows_q8_0_soa", &err), err));
        CL_CHECK((backend_ctx->get_rows.kernel_get_rows_q8_0_soa_trans = clCreateKernel(prog, "kernel_get_rows_q8_0_soa_trans", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        ANET_LOG_CONT(".");
    }
}

void anet_cl_get_rows(anet_backend_t backend, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst) {
    ANET_ASSERT(src0);
    ANET_ASSERT(src0->extra);
    ANET_ASSERT(src1);
    ANET_ASSERT(src1->extra);
    ANET_ASSERT(dst);
    ANET_ASSERT(dst->extra);

    ANET_TENSOR_LOCALS(int,      ne0, src0, ne);
    ANET_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    ANET_TENSOR_LOCALS(int,      ne1, src1, ne);
    ANET_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    ANET_TENSOR_LOCALS(int,      ne,  dst,  ne);
    ANET_TENSOR_LOCALS(cl_ulong, nb,  dst,  nb);

    anet_backend_opencl_context *backend_ctx = (anet_backend_opencl_context *)backend->context;

    anet_tensor_extra_cl * extra1 = (anet_tensor_extra_cl *)src1->extra;
    anet_tensor_extra_cl * extrad = (anet_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    cl_kernel kernel;

    // q8_0 converted to SoA at set_tensor: q and d live in the q8_0 extra of the parent tensor
    const bool q8_0_soa = src0->type == ANET_TYPE_Q8_0 && anet_cl_is_q8_0_soa(src0);
    const anet_tensor * soa_src = src0->view_src != nullptr ? src0->view_src : src0;

    if (q8_0_soa) {
        kernel = ((anet_tensor_extra_cl_q8_0 *) soa_src->extra)->transposed
            ? backend_ctx->get_rows.kernel_get_rows_q8_0_soa_trans
            : backend_ctx->get_rows.kernel_get_rows_q8_0_soa;
    } else {
        switch (src0->type) {
            case ANET_TYPE_F32:
                kernel = backend_ctx->get_rows.kernel_get_rows_f32;
                break;
            case ANET_TYPE_I32:
                kernel = backend_ctx->get_rows.kernel_get_rows_i32;
                break;
            case ANET_TYPE_F16:
                kernel = backend_ctx->get_rows.kernel_get_rows_f16;
                break;
            case ANET_TYPE_Q4_0:
                kernel = backend_ctx->get_rows.kernel_get_rows_q4_0;
                break;
            case ANET_TYPE_Q8_0:
                kernel = backend_ctx->get_rows.kernel_get_rows_q8_0;
                break;
            default:
                ANET_ASSERT(false && "not implemented");
        }
    }

    if (q8_0_soa) {
        anet_tensor_extra_cl_q8_0 * extra = (anet_tensor_extra_cl_q8_0 *) soa_src->extra;
        ANET_ASSERT(extra != nullptr);

        size_t view_offs = src0->view_offs;
        const int src_i03 = view_offs / soa_src->nb[3];
        view_offs %= soa_src->nb[3];
        const int src_i02 = view_offs / soa_src->nb[2];
        view_offs %= soa_src->nb[2];
        const int src_i01 = view_offs / soa_src->nb[1];
        view_offs %= soa_src->nb[1];
        ANET_ASSERT(view_offs == 0);

        cl_mem q_mem = extra->q;
        cl_mem d_mem = extra->d;
        cl_ulong offset_q = 0;
        cl_ulong offset_d = 0;
        const int nblk0 = ne00 / anet_blck_size(ANET_TYPE_Q8_0);
        const int src_ne01 = soa_src->ne[1];
        const int src_ne02 = soa_src->ne[2];

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q_mem));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset_q));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &d_mem));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset_d));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &nblk0));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &src_ne01));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &src_ne02));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &src_i01));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &src_i02));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &src_i03));
        CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne10));
        CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb10));
        CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb11));
        CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb12));
        CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb1));
        CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb2));
        CL_CHECK(clSetKernelArg(kernel, 20, sizeof(cl_ulong), &nb3));
    } else {
        anet_tensor_extra_cl * extra0 = (anet_tensor_extra_cl *)src0->extra;
        cl_ulong offset0 = extra0->offset + src0->view_offs;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &nb01));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb02));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb03));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne10));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb10));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
        CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb1));
        CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb2));
        CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb3));
    }

    int max_workgroup_size = backend_ctx->get_kernel_workgroup_size(kernel);
    int nth = 1;
    while (nth < ne00 && 2*nth <= max_workgroup_size) {
        nth *= 2;
    }

    int nchunks = 1;
    if (src0->type == ANET_TYPE_F32 || src0->type == ANET_TYPE_I32) {
        const int chunk_target = nth * 4;
        nchunks = (ne00 + chunk_target - 1) / chunk_target;
        nchunks = MAX(1, MIN(nchunks, 64));
    }

    size_t global_work_size[] = {(size_t)ne10*nth*nchunks, (size_t)ne11, (size_t)ne12};
    size_t local_work_size[] = {(size_t)nth, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
