#pragma once

#include "common-context.cuh"
#include "anet-backend-impl.h"

static inline bool anet_cuda_tensors_overlap(const anet_tensor * a, const anet_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + anet_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + anet_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
// check_inputs: also check inputs (sources without an op): an out node can reuse the memory of an input that only the fused nodes read
bool anet_cuda_check_fusion_memory_ranges(const anet_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const anet_tensor * may_alias    = nullptr,
                                          const bool          check_inputs = false);

// whether a mat-vec node can use the fused MMVQ path
bool anet_cuda_should_fuse_mul_mat_vec_q(const anet_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int anet_cuda_try_fuse(anet_backend_cuda_context * cuda_ctx, anet_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void anet_cuda_fusion_add_alloc_deps(anet_backend_cuda_context * cuda_ctx, anet_cgraph * cgraph, anet_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] reserve the converted copy of producer outputs read by quantized matmuls (called from graph_optimize)
void anet_cuda_convert_add_scratch(anet_cgraph * cgraph, anet_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] the rows of src1 as type, written by its producer in this evaluation, or nullptr
const void * anet_cuda_convert_lookup(const anet_backend_cuda_context & ctx, const anet_tensor * src1, anet_type type);

// move MUL_MATs on one src1 together for MMVQ groups, return whether groups exist (called from graph_optimize)
bool anet_cuda_fusion_reorder_mul_mat_vec_q(anet_backend_cuda_context * cuda_ctx, anet_cgraph * cgraph);
