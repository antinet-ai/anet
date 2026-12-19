// helper functions for anet-metal that are too difficult to implement in Objective-C

#pragma once

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct anet_tensor;
struct anet_cgraph;

enum anet_mem_range_type {
    MEM_RANGE_TYPE_SRC = 0,
    MEM_RANGE_TYPE_DST = 1,
};

// a helper object that can be used for reordering operations to improve concurrency
//
// the fundamental idea is that a set of tasks (either anet ops, or something else) can run concurrently if they
//   don't write to a memory that is being read by another task or written to by another task in the set
//
// with this structure, we can add tasks to the set, setting memory constraints. we can also check if a new task
//   can be added to the set without violating the constraints (i.e. if it can be executed concurrently with the
//   tasks already in the set)
//
typedef struct anet_mem_ranges * anet_mem_ranges_t;

anet_mem_ranges_t anet_mem_ranges_init(int debug);
void anet_mem_ranges_free(anet_mem_ranges_t mrs);

// remove all ranges from the set
void anet_mem_ranges_reset(anet_mem_ranges_t mrs);

// add src or dst ranges to track
bool anet_mem_ranges_add(anet_mem_ranges_t mrs, const struct anet_tensor * tensor);

// return false if:
// - new src range overlaps with any existing dst range
// - new dst range overlaps with any existing range (src or dst)
bool anet_mem_ranges_check(anet_mem_ranges_t mrs, const struct anet_tensor * tensor);

// reorder the nodes in the graph to improve concurrency, while respecting fusion
//
// note: this implementation is generic and not specific to metal
//       if it proves to work well, we can start using it for other backends in the future
void anet_graph_optimize(struct anet_cgraph * gf);

#ifdef __cplusplus
}
#endif
