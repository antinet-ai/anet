#pragma once

#include "anet.h"
#include "anet-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ANET_ET_NAME "ET"

// backend API
ANET_BACKEND_API anet_guid_t     anet_backend_et_guid(void);
ANET_BACKEND_API anet_backend_t anet_backend_et_init(size_t devidx);

ANET_BACKEND_API bool anet_backend_is_et(anet_backend_t backend);
ANET_BACKEND_API int  anet_backend_et_get_device_count(void);
ANET_BACKEND_API void anet_backend_et_get_device_description(int devidx, char * description, size_t description_size);
ANET_BACKEND_API void anet_backend_et_get_device_memory(int devidx, size_t * free, size_t * total);

ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_et_buffer_type(size_t dev_num);
ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_et_host_buffer_type(void);

ANET_BACKEND_API anet_backend_reg_t anet_backend_et_reg(void);

#ifdef  __cplusplus
}
#endif
