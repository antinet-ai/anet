#pragma once

#include "anet.h"
#include "anet-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define ANET_WEBGPU_NAME "WebGPU"

// Needed for examples in anet
ANET_BACKEND_API anet_backend_t anet_backend_webgpu_init(void);

ANET_BACKEND_API anet_backend_reg_t anet_backend_webgpu_reg(void);

#ifdef  __cplusplus
}
#endif
