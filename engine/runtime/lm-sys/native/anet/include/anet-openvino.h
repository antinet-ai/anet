#pragma once

#include "anet-backend.h"

#include <cstring>

#ifdef __cplusplus
extern "C" {
#endif

#define ANET_OPENVINO_NAME "OPENVINO"

// backend API
ANET_BACKEND_API anet_backend_t anet_backend_openvino_init(int device);

ANET_BACKEND_API bool anet_backend_is_openvino(anet_backend_t backend);

ANET_BACKEND_API bool anet_backend_buffer_is_openvino(anet_backend_buffer_t buffer);

ANET_BACKEND_API bool anet_backend_buft_is_openvino(anet_backend_buffer_type_t buft);

ANET_BACKEND_API bool anet_backend_buft_is_openvino_host(anet_backend_buffer_type_t buft);

ANET_BACKEND_API size_t anet_backend_openvino_buffer_get_ctx_id(anet_backend_buffer_t buffer);

// device buffer
ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_openvino_buffer_type(int device);

ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_openvino_host_buffer_type(int device);

ANET_BACKEND_API int anet_backend_openvino_get_device_count(void);

ANET_BACKEND_API anet_backend_reg_t anet_backend_openvino_reg(void);

#ifdef __cplusplus
}
#endif
