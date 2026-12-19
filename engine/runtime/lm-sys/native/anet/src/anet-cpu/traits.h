#pragma once
#include "anet-backend-impl.h"
#include "anet-cpu-impl.h"
#include "anet.h"

#ifdef __cplusplus
#    include <vector>
extern "C" {
#endif

// return true if op part of extra "accelerator"
bool anet_cpu_extra_compute_forward(struct anet_compute_params * params, struct anet_tensor * op);
bool anet_cpu_extra_work_size(int n_threads, const struct anet_tensor * op, size_t * size);

#ifdef __cplusplus
}

namespace anet::cpu {
// register in tensor->extra
class tensor_traits {
  public:
    virtual ~tensor_traits();
    virtual bool work_size(int n_threads, const struct anet_tensor * op, size_t & size)        = 0;
    virtual bool compute_forward(struct anet_compute_params * params, struct anet_tensor * op) = 0;
};

class extra_buffer_type {
  public:
    virtual ~extra_buffer_type();
    virtual bool            supports_op(anet_backend_dev_t dev, const struct anet_tensor * op) = 0;
    virtual tensor_traits * get_tensor_traits(const struct anet_tensor * op)                   = 0;
};
}  // namespace anet::cpu

// implemented in anet-cpu.cpp.
std::vector<anet_backend_buffer_type_t> & anet_backend_cpu_get_extra_buffer_types();

#endif
