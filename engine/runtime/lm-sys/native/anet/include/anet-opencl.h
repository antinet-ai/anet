#ifndef ANET_OPENCL_H
#define ANET_OPENCL_H

#include "anet.h"
#include "anet-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

//
// backend API
//
ANET_BACKEND_API anet_backend_t anet_backend_opencl_init(void);
ANET_BACKEND_API bool anet_backend_is_opencl(anet_backend_t backend);

ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_opencl_buffer_type(void);
ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_opencl_host_buffer_type(void);

ANET_BACKEND_API anet_backend_reg_t anet_backend_opencl_reg(void);

#ifdef  __cplusplus
}
#endif

#endif // ANET_OPENCL_H
