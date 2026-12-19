// Note: this description is outdated
//
// An interface allowing to compute anet_cgraph with Metal
//
// This is a fully functional interface that extends anet with GPU support for Apple devices.
// A similar interface can be created for other GPU backends (e.g. Vulkan, CUDA, etc.)
//
// How it works?
//
// As long as your program can create and evaluate a anet_cgraph on the CPU, you can use this
// interface to evaluate the same graph on the GPU. Instead of using anet_graph_compute(), you
// use anet_metal_graph_compute() (or anet_vulkan_graph_compute(), etc.)
//
// You only need to make sure that all memory buffers that you used during the graph creation
// are mapped to the device memory with the anet_metal_add_buffer() function. This mapping is
// used during the graph evaluation to determine the arguments of the compute kernels.
//
// Synchronization between device and host memory (for example for input and output tensors)
// is done with the anet_metal_set_tensor() and anet_metal_get_tensor() functions.
//

#pragma once

#include "anet.h"
#include "anet-backend.h"

#include <stddef.h>
#include <stdbool.h>

struct anet_tensor;
struct anet_cgraph;

#ifdef __cplusplus
extern "C" {
#endif

//
// backend API
// user-code should use only these functions
//

// TODO: remove in the future
ANET_BACKEND_API anet_backend_t anet_backend_metal_init(void);

ANET_BACKEND_API bool anet_backend_is_metal(anet_backend_t backend);

ANET_BACKEND_API void anet_backend_metal_set_abort_callback(anet_backend_t backend, anet_abort_callback abort_callback, void * user_data);

// helper to check if the device supports a specific family
// ideally, the user code should be doing these checks
// ref: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
ANET_BACKEND_API bool anet_backend_metal_supports_family(anet_backend_t backend, int family);

// capture all command buffers committed the next time `anet_backend_graph_compute` is called
ANET_BACKEND_API void anet_backend_metal_capture_next_compute(anet_backend_t backend);

ANET_BACKEND_API anet_backend_reg_t anet_backend_metal_reg(void);

#ifdef __cplusplus
}
#endif
