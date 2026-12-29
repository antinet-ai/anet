#pragma once

#include "anet-metal-device.h"

#ifdef __cplusplus
extern "C" {
#endif

//
// backend context
//

typedef struct anet_metal * anet_metal_t;

anet_metal_t anet_metal_init(anet_metal_device_t dev);
void anet_metal_free(anet_metal_t ctx);

const char * anet_metal_get_name(anet_metal_t ctx);

void anet_metal_synchronize(anet_metal_t ctx);

void anet_metal_set_tensor_async(anet_metal_t ctx, struct anet_tensor * tensor, const void * data, size_t offset, size_t size);
void anet_metal_get_tensor_async(anet_metal_t ctx, const struct anet_tensor * tensor, void * data, size_t offset, size_t size);
bool anet_metal_cpy_tensor_async(anet_metal_t ctx_src, anet_metal_t ctx_dst, const struct anet_tensor * src, struct anet_tensor * dst);

enum anet_status anet_metal_graph_compute (anet_metal_t ctx, struct anet_cgraph * gf);
void             anet_metal_graph_optimize(anet_metal_t ctx, struct anet_cgraph * gf);

void anet_metal_event_record(anet_metal_t ctx, anet_metal_event_t ev);
void anet_metal_event_wait  (anet_metal_t ctx, anet_metal_event_t ev);

anet_metal_event_t anet_metal_get_ev_cpy(anet_metal_t ctx);

void anet_metal_set_n_cb            (anet_metal_t ctx, int n_cb);
void anet_metal_set_abort_callback  (anet_metal_t ctx, anet_abort_callback abort_callback, void * user_data);

bool anet_metal_supports_family     (anet_metal_t ctx, int family);
void anet_metal_capture_next_compute(anet_metal_t ctx);

#ifdef __cplusplus
}
#endif
