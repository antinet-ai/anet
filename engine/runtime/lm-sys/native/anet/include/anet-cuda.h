#pragma once

#include "anet.h"
#include "anet-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef ANET_USE_HIP
#define ANET_CUDA_NAME "ROCm"
#define ANET_CUBLAS_NAME "hipBLAS"
#elif defined(ANET_USE_MUSA)
#define ANET_CUDA_NAME "MUSA"
#define ANET_CUBLAS_NAME "muBLAS"
#elif defined(ANET_USE_HGGC)
#define ANET_CUDA_NAME "HGGC"
#define ANET_CUBLAS_NAME "ACBLAS"
#else
#define ANET_CUDA_NAME "CUDA"
#define ANET_CUBLAS_NAME "cuBLAS"
#endif
#define ANET_CUDA_MAX_DEVICES       16

// backend API
ANET_BACKEND_API anet_backend_t anet_backend_cuda_init(int device);

ANET_BACKEND_API bool anet_backend_is_cuda(anet_backend_t backend);

// device buffer
ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
ANET_BACKEND_API bool anet_backend_cuda_allreduce_tensor(anet_backend_t * backends, struct anet_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
ANET_BACKEND_API anet_backend_buffer_type_t anet_backend_cuda_host_buffer_type(void);

ANET_BACKEND_API int  anet_backend_cuda_get_device_count(void);
ANET_BACKEND_API void anet_backend_cuda_get_device_description(int device, char * description, size_t description_size);
ANET_BACKEND_API void anet_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

ANET_BACKEND_API bool anet_backend_cuda_register_host_buffer(void * buffer, size_t size);
ANET_BACKEND_API void anet_backend_cuda_unregister_host_buffer(void * buffer);

ANET_BACKEND_API anet_backend_reg_t anet_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
