#pragma once

#include "anet.h"
#include "anet-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

ANET_BACKEND_API anet_backend_reg_t anet_backend_virtgpu_reg();

#ifdef  __cplusplus
}
#endif
