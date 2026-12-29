// helper functions for anet-metal that are too difficult to implement in Objective-C

#pragma once

#include "anet.h"

#include <stdbool.h>
#include <stddef.h>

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

// reorder the nodes in the graph to improve concurrency, while respecting the fusions of a device with props
//
// note: this implementation is generic and not specific to metal
//       if it proves to work well, we can start using it for other backends in the future
void anet_graph_optimize(struct anet_cgraph * gf);

// mat-mat vs mat-vec dispatch; used by both supports_op and anet_metal_op_mul_mat*
bool anet_metal_op_mul_mat_use_fwht (const struct anet_tensor * op, size_t max_tg_mem);
bool anet_metal_op_mul_mat_use_mm   (const struct anet_tensor * op, bool has_simdgroup_mm);
bool anet_metal_op_mul_mat_id_use_mm(const struct anet_tensor * op, bool has_simdgroup_mm);

bool anet_metal_op_mul_mat_use_mma    (const struct anet_tensor * op);
bool anet_metal_op_mul_mat_may_use_mma(const struct anet_tensor * op); // graph structure only

// the few-row MMA kernel for a src0 type and rt src1 tiles: per 32-weight block (q4_0, q8_0 with one tile), q5_K, or the generic 64-weight chunk kernel
enum anet_metal_mma_kind { ANET_METAL_MMA_KIND_BLK, ANET_METAL_MMA_KIND_Q5_K, ANET_METAL_MMA_KIND_GEN };
enum anet_metal_mma_kind anet_metal_mul_mv_mma_kind(enum anet_type type, int rt);

// the src1 tiles of the few-row MMA kernels for mat-mul op: one 8-row tile, or two above 8 rows
int anet_metal_mul_mv_mma_rt(const struct anet_tensor * op);

// the weights of K per simdgroup step of the few-row MMA kernel for a src0 type and rt src1 tiles, 0 if none takes the type
int64_t anet_metal_mul_mv_mma_k_step(enum anet_type type, int rt);

#ifdef __cplusplus
}
#endif
