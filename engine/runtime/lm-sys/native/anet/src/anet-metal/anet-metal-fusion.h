// single source of truth for the fusions supported by the Metal backend
//
// every fusable subgraph is declared exactly once as a anet_metal_fusion entry in
// the table in anet-metal-fusion.cpp. both the graph optimizer (anet_metal_fusion_max)
// and the op encoders (anet_metal_fusion_next) consult this same table with the same device
// properties. a check that passes in FULL mode also passes in STRUCTURAL mode, so the encoders
// fuse only groups that the optimizer may pack.

#pragma once

#include "anet-impl.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct anet_metal_device_props;

// the maximum number of nodes that can be fused in a single kernel
// (also the maximum length of a packed fusion group during graph optimization)
#define ANET_METAL_FUSION_MAX 16

typedef enum anet_metal_fusion_mode {
    // structural checks for the graph optimizer, which runs before the graph tensors are allocated (weights
    // already are); a check may skip conditions that differ between batch sizes, and so accept more than FULL
    ANET_METAL_FUSION_STRUCTURAL = 0,
    // full checks, including buffer placement; used by the op encoders
    ANET_METAL_FUSION_FULL,
} anet_metal_fusion_mode;

// identifier of each fusion pattern so the op encoders know which kernel to use
typedef enum anet_metal_fusion_id {
    ANET_METAL_FUSION_NONE = 0,
    ANET_METAL_FUSION_NORM_MUL,     // NORM/RMS_NORM + MUL
    ANET_METAL_FUSION_NORM_MUL_ADD, // NORM/RMS_NORM + MUL + ADD
    ANET_METAL_FUSION_NORM_SCALE,   // NORM/RMS_NORM + SCALE
    ANET_METAL_FUSION_ADD_CHAIN,    // ADD x N (N in [2, 7])
    ANET_METAL_FUSION_SNAKE,        // MUL + SIN + SQR + MUL + ADD
    ANET_METAL_FUSION_GDN_CACHE,    // GATED_DELTA_NET + CPY (write snapshots into the recurrent cache)
    ANET_METAL_FUSION_TOPK_MOE,     // SOFT_MAX + ARGSORT + GET_ROWS + norm/scale (MoE routing)
    ANET_METAL_FUSION_MOE_REDUCE,   // MUL + expert VIEWs + ADD chain (MoE output reduction)
    ANET_METAL_FUSION_SSM_CONV_SILU, // SSM_CONV + UNARY (silu)
    ANET_METAL_FUSION_MUL_MAT_ADD,  // MUL_MAT + ADD (residual added in the few-row MMA store)
} anet_metal_fusion_id;

struct anet_metal_fusion; // defined in anet-metal-fusion.cpp

typedef struct anet_metal_fusion anet_metal_fusion;

// access the fusion identifier without exposing the full pattern definition
anet_metal_fusion_id anet_metal_fusion_get_id(const struct anet_metal_fusion * fusion);

// apply any alloc-dependencies required by the fused kernels during graph optimize
void anet_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, struct anet_tensor *, struct anet_tensor *),
        struct anet_cgraph * gf);

// ---- shared fusion info ---------------------------------------------------

// shared fusion debugging context, owned by the device; newly created backend contexts for that
// device register with it so the fusion counters are race-free and accumulate across contexts.
struct anet_metal_fusion_info; // defined in anet-metal-fusion.cpp

struct anet_metal_fusion_info * anet_metal_fusion_info_init(bool enabled, int debug);
void anet_metal_fusion_info_free(struct anet_metal_fusion_info * finfo);

bool anet_metal_fusion_info_enabled(const struct anet_metal_fusion_info * finfo);
bool anet_metal_fusion_info_stats  (const struct anet_metal_fusion_info * finfo);
int  anet_metal_fusion_info_debug  (const struct anet_metal_fusion_info * finfo);

int          anet_metal_fusion_info_n_fusions(const struct anet_metal_fusion_info * finfo);
const char * anet_metal_fusion_info_label    (const struct anet_metal_fusion_info * finfo, int idx);
uint64_t     anet_metal_fusion_info_count    (const struct anet_metal_fusion_info * finfo, int idx);

void anet_metal_fusion_info_count_fusion(struct anet_metal_fusion_info * finfo, const struct anet_metal_fusion * fusion);
void anet_metal_fusion_info_set_enabled (struct anet_metal_fusion_info * finfo, bool enabled);

void anet_metal_fusion_info_stats_init (      struct anet_metal_fusion_info * finfo);
void anet_metal_fusion_info_stats_reset(      struct anet_metal_fusion_info * finfo);
int  anet_metal_fusion_info_stats_get  (const struct anet_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n);
void anet_metal_fusion_info_labels_init(      struct anet_metal_fusion_info * finfo);

// compute phase: longest fusion starting at idx (a position in node_idxs) that matches in `mode` on a device with
// props. returns the matching pattern (nullptr if no fusion) and sets *n_out to the number of nodes consumed.
const anet_metal_fusion * anet_metal_fusion_next(
        const struct anet_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        anet_metal_fusion_mode mode,
        int * n_out);

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused on a device with props, chaining patterns back-to-back. returns at least 1.
int anet_metal_fusion_max(const struct anet_cgraph * gf, int idx);

#ifdef __cplusplus
}
#endif
