#pragma once

#include "anet.h"
#include "anet-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// device buffer
ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_zdnn_buffer_type(void);

ANET_BACKEND_API anet_backend_reg_t anet_backend_zdnn_reg(void);

#ifdef __cplusplus
}
#endif
