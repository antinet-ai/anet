#pragma once

#include "anet-backend.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

#define ANET_HRX_NAME "HRX"

ANET_BACKEND_API anet_backend_t             anet_backend_hrx_init(size_t device);
ANET_BACKEND_API bool                       anet_backend_is_hrx(anet_backend_t backend);
ANET_BACKEND_API int                        anet_backend_hrx_get_device_count(void);
ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_hrx_buffer_type(size_t device);
ANET_BACKEND_API anet_backend_reg_t         anet_backend_hrx_reg(void);

#ifdef __cplusplus
}
#endif // __cplusplus
