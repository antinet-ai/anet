#pragma once

#include "anet-backend.h"
#include "anet.h"

#ifdef __cplusplus
extern "C" {
#endif

// backend API
ANET_BACKEND_API anet_backend_t anet_backend_zendnn_init(void);

ANET_BACKEND_API bool anet_backend_is_zendnn(anet_backend_t backend);

// number of threads used for zendnn operations
ANET_BACKEND_API void anet_backend_zendnn_set_n_threads(anet_backend_t backend_zendnn, int n_threads);

ANET_BACKEND_API anet_backend_reg_t anet_backend_zendnn_reg(void);

#ifdef __cplusplus
}
#endif
