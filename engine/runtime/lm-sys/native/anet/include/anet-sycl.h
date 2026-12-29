//  MIT license
//

#pragma once

#include "anet.h"
#include "anet-backend.h"

#define ANET_SYCL_NAME "SYCL"
#define ANET_SYCL_MAX_DEVICES 48

#ifdef  __cplusplus
extern "C" {
#endif

// backend API
ANET_BACKEND_API anet_backend_t anet_backend_sycl_init(int device);

ANET_BACKEND_API bool anet_backend_is_sycl(anet_backend_t backend);

// devide buffer
ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_sycl_buffer_type(int device);

// split tensor buffer that splits matrices by rows across multiple devices
ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_sycl_split_buffer_type(int main_device, const float * tensor_split);

// Tensor parallelism (--split-mode tensor): comm_init/free/allreduce_tensor
// trio queried by the meta-backend via anet_backend_reg_get_proc_address.
// See typedefs in anet/include/anet-backend.h. Mirrors the CUDA backend's
// pattern (anet_backend_cuda_comm_*).
ANET_BACKEND_API void * anet_backend_sycl_comm_init(anet_backend_t * backends, size_t n_backends);
ANET_BACKEND_API void   anet_backend_sycl_comm_free(void * comm_ctx);
ANET_BACKEND_API bool   anet_backend_sycl_comm_allreduce_tensor(void * comm_ctx, struct anet_tensor ** tensors);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
// pins on device 0 - a copy between another device and this memory can fail,
// use anet_backend_dev_host_buffer_type to pin on the device that does the copy
ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_sycl_host_buffer_type(void);

ANET_BACKEND_API void anet_backend_sycl_print_sycl_devices(void);
ANET_BACKEND_API void anet_backend_sycl_get_gpu_list(int *id_list, int max_len);
ANET_BACKEND_API void anet_backend_sycl_get_device_description(int device,
                                                       char *description,
                                                       size_t description_size);
ANET_BACKEND_API int  anet_backend_sycl_get_device_count(void);
ANET_BACKEND_API void anet_backend_sycl_get_device_memory(int device, size_t *free, size_t *total);

// SYCL doesn't support registering host memory, keep here for reference
// ANET_BACKEND_API bool anet_backend_sycl_register_host_buffer(void * buffer, size_t size);
// ANET_BACKEND_API void anet_backend_sycl_unregister_host_buffer(void * buffer);

ANET_BACKEND_API anet_backend_reg_t anet_backend_sycl_reg(void);

#ifdef  __cplusplus
}
#endif
