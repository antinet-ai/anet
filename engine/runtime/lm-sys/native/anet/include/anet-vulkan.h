#pragma once

#include "anet.h"
#include "anet-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define ANET_VK_NAME "Vulkan"
#define ANET_VK_MAX_DEVICES 16

// backend API
ANET_BACKEND_API anet_backend_t anet_backend_vk_init(size_t dev_num);

ANET_BACKEND_API bool anet_backend_is_vk(anet_backend_t backend);
ANET_BACKEND_API int  anet_backend_vk_get_device_count(void);
ANET_BACKEND_API void anet_backend_vk_get_device_description(int device, char * description, size_t description_size);
ANET_BACKEND_API void anet_backend_vk_get_device_memory(int device, size_t * free, size_t * total);

ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_vk_buffer_type(size_t dev_num);
// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_vk_host_buffer_type(void);

ANET_BACKEND_API anet_backend_reg_t anet_backend_vk_reg(void);

#ifdef  __cplusplus
}
#endif
