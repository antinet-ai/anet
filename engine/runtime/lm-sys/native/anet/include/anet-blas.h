#pragma once

#include "anet.h"
#include "anet-backend.h"


#ifdef  __cplusplus
extern "C" {
#endif

// backend API
ANET_BACKEND_API anet_backend_t anet_backend_blas_init(void);

ANET_BACKEND_API bool anet_backend_is_blas(anet_backend_t backend);

// number of threads used for conversion to float
// for openblas and blis, this will also set the number of threads used for blas operations
ANET_BACKEND_API void anet_backend_blas_set_n_threads(anet_backend_t backend_blas, int n_threads);

ANET_BACKEND_API anet_backend_reg_t anet_backend_blas_reg(void);


#ifdef  __cplusplus
}
#endif
