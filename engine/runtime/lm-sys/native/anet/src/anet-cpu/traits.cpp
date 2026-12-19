#include "traits.h"

#include "anet-backend-impl.h"
#include "anet-backend.h"

namespace anet::cpu {
tensor_traits::~tensor_traits() {}

extra_buffer_type::~extra_buffer_type() {}
}  // namespace anet::cpu

bool anet_cpu_extra_compute_forward(struct anet_compute_params * params, struct anet_tensor * op) {
    for (auto extra : anet_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra     = (anet::cpu::extra_buffer_type *) extra->context;
            auto tensor_traits = buf_extra->get_tensor_traits(op);
            if (tensor_traits && tensor_traits->compute_forward(params, op)) {
                return true;
            }
        }
    }
    return false;
}

bool anet_cpu_extra_work_size(int n_threads, const struct anet_tensor * op, size_t * size) {
    for (auto extra : anet_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra     = (anet::cpu::extra_buffer_type *) extra->context;
            auto tensor_traits = buf_extra->get_tensor_traits(op);
            if (tensor_traits && tensor_traits->work_size(n_threads, op, *size)) {
                return true;
            }
        }
    }
    return false;
}
