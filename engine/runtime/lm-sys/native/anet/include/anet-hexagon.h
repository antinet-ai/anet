#pragma once

#include "anet.h"
#include "anet-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// backend API
ANET_BACKEND_API anet_backend_t anet_backend_hexagon_init(void);

ANET_BACKEND_API bool anet_backend_is_hexagon(anet_backend_t backend);

ANET_BACKEND_API anet_backend_reg_t anet_backend_hexagon_reg(void);

#ifdef  __cplusplus
}
#endif
