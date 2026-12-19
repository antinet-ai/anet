#pragma once

#include "anet-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define RPC_PROTO_MAJOR_VERSION    5
#define RPC_PROTO_MINOR_VERSION    0
#define RPC_PROTO_PATCH_VERSION    0

#ifdef  __cplusplus
static_assert(ANET_OP_COUNT == 101, "ANET_OP_COUNT has changed - update RPC_PROTO_PATCH_VERSION");
#endif

#define ANET_RPC_MAX_SERVERS       16

// backend API
ANET_BACKEND_API anet_backend_t anet_backend_rpc_init(const char * endpoint, uint32_t device);
ANET_BACKEND_API bool anet_backend_is_rpc(anet_backend_t backend);

ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_rpc_buffer_type(const char * endpoint, uint32_t device);

ANET_BACKEND_API void anet_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total);

ANET_BACKEND_API void anet_backend_rpc_start_server(const char * endpoint, const char * cache_dir,
                                                    size_t n_threads, size_t n_devices, anet_backend_dev_t * devices);

ANET_BACKEND_API anet_backend_reg_t anet_backend_rpc_reg(void);
ANET_BACKEND_API anet_backend_reg_t anet_backend_rpc_add_server(const char * endpoint);

#ifdef  __cplusplus
}
#endif
