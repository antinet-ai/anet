#pragma once

#include "anet.h"

#ifdef  __cplusplus
extern "C" {
#endif

typedef struct anet_backend_buffer_type * anet_backend_buffer_type_t;
typedef struct      anet_backend_buffer * anet_backend_buffer_t;
typedef struct             anet_backend * anet_backend_t;

// Tensor allocator
struct anet_tallocr {
    anet_backend_buffer_t buffer;
    void * base;
    size_t alignment;
    size_t offset;
};

ANET_API struct anet_tallocr anet_tallocr_new(anet_backend_buffer_t buffer);
ANET_API enum anet_status    anet_tallocr_alloc(struct anet_tallocr * talloc, struct anet_tensor * tensor);

// Graph allocator
/*
  Example usage:
    anet_gallocr_t galloc = anet_gallocr_new(anet_backend_cpu_buffer_type());

    // optional: create a worst-case graph and reserve the buffers to avoid reallocations
    anet_gallocr_reserve(galloc, build_graph(max_batch));

    // allocate the graph
    struct anet_cgraph * graph = build_graph(batch);
    anet_gallocr_alloc_graph(galloc, graph);

    printf("compute buffer size: %zu bytes\n", anet_gallocr_get_buffer_size(galloc, 0));

    // evaluate the graph
    anet_backend_graph_compute(backend, graph);
*/

// special tensor flags for use with the graph allocator:
//   anet_set_input(): all input tensors are allocated at the beginning of the graph in non-overlapping addresses
//   anet_set_output(): output tensors are never freed and never overwritten

typedef struct anet_gallocr * anet_gallocr_t;

ANET_API anet_gallocr_t anet_gallocr_new(anet_backend_buffer_type_t buft);
ANET_API anet_gallocr_t anet_gallocr_new_n(anet_backend_buffer_type_t * bufts, int n_bufs);
ANET_API void           anet_gallocr_free(anet_gallocr_t galloc);

// pre-allocate buffers from a measure graph - does not allocate or modify the graph
// call with a worst-case graph to avoid buffer reallocations
// not strictly required for single buffer usage: anet_gallocr_alloc_graph will reallocate the buffers automatically if needed
// returns false if the buffer allocation failed
// anet_gallocr_resrve_n_size writes the buffer sizes per galloc buffer that would be allocated by anet_gallocr_reserve_n to sizes
ANET_API bool anet_gallocr_reserve(anet_gallocr_t galloc, struct anet_cgraph * graph);
ANET_API void anet_gallocr_reserve_n_size(
    anet_gallocr_t galloc,
    struct anet_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids,
    size_t * sizes);
ANET_API bool anet_gallocr_reserve_n(
    anet_gallocr_t galloc,
    struct anet_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids);

// automatic reallocation if the topology changes when using a single buffer
// returns false if using multiple buffers and a re-allocation is needed (call anet_gallocr_reserve_n first to set the node buffers)
ANET_API bool anet_gallocr_alloc_graph(anet_gallocr_t galloc, struct anet_cgraph * graph);

ANET_API size_t anet_gallocr_get_buffer_size(anet_gallocr_t galloc, int buffer_id);

// the size the buffer would have for all graphs measured with anet_gallocr_reserve_n_size, those of allocators that share it included
ANET_API size_t anet_gallocr_get_measured_size(anet_gallocr_t galloc, int buffer_id);

// what the allocator itself holds in host memory to plan a graph
ANET_API size_t anet_gallocr_get_host_size(anet_gallocr_t galloc);

// create an allocator that allocates its graphs in the buffers of parent, the buffers grow to fit the graphs of the parent and of all its children
// and are freed with the last of these allocators
// graphs of allocators that share buffers must not be computed at the same time, the caller orders them
ANET_API anet_gallocr_t anet_gallocr_new_child(anet_gallocr_t parent);

// false if not allocated yet, or if an allocator that uses the same buffers reallocated them (or reset them, when the reset frees tensor state) since
ANET_API bool anet_gallocr_can_reuse(anet_gallocr_t galloc);

// Utils
// Create a buffer and allocate all the tensors in a anet_context

// returns the size of the buffer that would be allocated by anet_backend_alloc_ctx_tensors_from_buft. returns 0 on failure
ANET_API size_t                       anet_backend_alloc_ctx_tensors_from_buft_size(struct anet_context * ctx, anet_backend_buffer_type_t buft);
// returns NULL on failure or if all tensors in ctx are already allocated or zero-sized
ANET_API struct anet_backend_buffer * anet_backend_alloc_ctx_tensors_from_buft(struct anet_context * ctx, anet_backend_buffer_type_t buft);
ANET_API struct anet_backend_buffer * anet_backend_alloc_ctx_tensors(struct anet_context * ctx, anet_backend_t backend);

#ifdef  __cplusplus
}
#endif
