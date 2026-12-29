#pragma once

#include "anet.h"
#include "anet-alloc.h"

#ifdef ANET_BACKEND_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__) && !defined(ANET_IS_DEVICE_COMPILE)
#        ifdef ANET_BACKEND_BUILD
#            define ANET_BACKEND_API __declspec(dllexport) extern
#        else
#            define ANET_BACKEND_API __declspec(dllimport) extern
#        endif
#    else
#        define ANET_BACKEND_API __attribute__ ((visibility ("default"))) extern
#    endif
#else
#    define ANET_BACKEND_API extern
#endif

#ifdef  __cplusplus
extern "C" {
#endif

    typedef struct anet_backend_buffer_type * anet_backend_buffer_type_t;
    typedef struct anet_backend_buffer * anet_backend_buffer_t;
    typedef struct anet_backend_event * anet_backend_event_t;
    typedef struct anet_backend * anet_backend_t;
    typedef void * anet_backend_graph_plan_t;
    typedef struct anet_backend_reg * anet_backend_reg_t;
    typedef struct anet_backend_device * anet_backend_dev_t;


    //
    // Backend buffer type
    //

    ANET_API const char *          anet_backend_buft_name            (anet_backend_buffer_type_t buft);
    ANET_API anet_backend_buffer_t anet_backend_buft_alloc_buffer    (anet_backend_buffer_type_t buft, size_t size);
    ANET_API anet_backend_buffer_t anet_backend_buft_alloc_buffer_n  (anet_backend_buffer_type_t buft, struct anet_tensor ** tensors, int n_tensors);
    ANET_API size_t                anet_backend_buft_get_alignment   (anet_backend_buffer_type_t buft);
    ANET_API size_t                anet_backend_buft_get_max_size    (anet_backend_buffer_type_t buft);
    ANET_API size_t                anet_backend_buft_get_alloc_size  (anet_backend_buffer_type_t buft, const struct anet_tensor * tensor);
    ANET_API size_t                anet_backend_buft_get_alloc_size_n(anet_backend_buffer_type_t buft, struct anet_tensor ** tensors, int n_tensors);
    ANET_API bool                  anet_backend_buft_is_host         (anet_backend_buffer_type_t buft);
    ANET_API anet_backend_dev_t    anet_backend_buft_get_device      (anet_backend_buffer_type_t buft);

    //
    // Backend buffer
    //

    enum anet_backend_buffer_usage {
        ANET_BACKEND_BUFFER_USAGE_ANY = 0,
        ANET_BACKEND_BUFFER_USAGE_WEIGHTS = 1,
        ANET_BACKEND_BUFFER_USAGE_COMPUTE = 2,
    };

    ANET_API const char *                   anet_backend_buffer_name          (anet_backend_buffer_t buffer);
    ANET_API void                           anet_backend_buffer_free          (anet_backend_buffer_t buffer);
    ANET_API void *                         anet_backend_buffer_get_base      (anet_backend_buffer_t buffer);
    ANET_API size_t                         anet_backend_buffer_get_size      (anet_backend_buffer_t buffer);
    ANET_API enum anet_status               anet_backend_buffer_init_tensor   (anet_backend_buffer_t buffer, struct anet_tensor * tensor);
    ANET_API size_t                         anet_backend_buffer_get_alignment (anet_backend_buffer_t buffer);
    ANET_API size_t                         anet_backend_buffer_get_max_size  (anet_backend_buffer_t buffer);
    ANET_API size_t                         anet_backend_buffer_get_alloc_size(anet_backend_buffer_t buffer, const struct anet_tensor * tensor);
    ANET_API void                           anet_backend_buffer_clear         (anet_backend_buffer_t buffer, uint8_t value);
    ANET_API bool                           anet_backend_buffer_is_host       (anet_backend_buffer_t buffer);
    ANET_API void                           anet_backend_buffer_set_usage     (anet_backend_buffer_t buffer, enum anet_backend_buffer_usage usage);
    ANET_API enum anet_backend_buffer_usage anet_backend_buffer_get_usage     (anet_backend_buffer_t buffer);
    ANET_API anet_backend_buffer_type_t     anet_backend_buffer_get_type      (anet_backend_buffer_t buffer);
    ANET_API void                           anet_backend_buffer_reset         (anet_backend_buffer_t buffer);

    // tensor copy between different backends
    ANET_API void anet_backend_tensor_copy  (const struct anet_tensor * src, struct anet_tensor * dst);
    ANET_API void anet_backend_tensor_copy_n(const struct anet_tensor * const * srcs, struct anet_tensor * const * dsts, size_t n_tensors);

    //
    // Backend (stream)
    //

    ANET_API anet_guid_t  anet_backend_guid(anet_backend_t backend);
    ANET_API const char * anet_backend_name(anet_backend_t backend);
    ANET_API void         anet_backend_free(anet_backend_t backend);

    ANET_API anet_backend_buffer_type_t anet_backend_get_default_buffer_type(anet_backend_t backend);
    ANET_API anet_backend_buffer_t      anet_backend_alloc_buffer(anet_backend_t backend, size_t size);
    ANET_API size_t                     anet_backend_get_alignment(anet_backend_t backend);
    ANET_API size_t                     anet_backend_get_max_size(anet_backend_t backend);

    ANET_API void anet_backend_tensor_set_async   (anet_backend_t backend,       struct anet_tensor * tensor, const void * data, size_t offset, size_t size);
    ANET_API void anet_backend_tensor_get_async   (anet_backend_t backend, const struct anet_tensor * tensor,       void * data, size_t offset, size_t size);
    ANET_API void anet_backend_tensor_set_2d_async(anet_backend_t backend,       struct anet_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    ANET_API void anet_backend_tensor_get_2d_async(anet_backend_t backend, const struct anet_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);

    // "offset" refers to the offset in tensor->data for setting/getting data
    ANET_API void anet_backend_tensor_set   (      struct anet_tensor * tensor, const void * data, size_t offset, size_t size);
    ANET_API void anet_backend_tensor_get   (const struct anet_tensor * tensor,       void * data, size_t offset, size_t size);
    ANET_API void anet_backend_tensor_set_2d(      struct anet_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    ANET_API void anet_backend_tensor_get_2d(const struct anet_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    ANET_API void anet_backend_tensor_set_n (      struct anet_tensor * const * tensors, const void * data, const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors);
    ANET_API void anet_backend_tensor_get_n (const struct anet_tensor * const * tensors,       void * data, const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors);
    ANET_API void anet_backend_tensor_memset(      struct anet_tensor * tensor,     uint8_t value, size_t offset, size_t size);

    ANET_API void anet_backend_synchronize(anet_backend_t backend);

    ANET_API anet_backend_graph_plan_t anet_backend_graph_plan_create(anet_backend_t backend, struct anet_cgraph * cgraph);
    ANET_API void                      anet_backend_graph_plan_free  (anet_backend_t backend, anet_backend_graph_plan_t plan);

    ANET_API enum anet_status anet_backend_graph_plan_compute (anet_backend_t backend, anet_backend_graph_plan_t plan);
    ANET_API enum anet_status anet_backend_graph_compute      (anet_backend_t backend, struct anet_cgraph * cgraph);
    ANET_API enum anet_status anet_backend_graph_compute_async(anet_backend_t backend, struct anet_cgraph * cgraph);

    // NOTE: will be removed, use device version instead
    ANET_API bool anet_backend_supports_op(anet_backend_t backend, const struct anet_tensor * op);
    ANET_API bool anet_backend_supports_buft(anet_backend_t backend, anet_backend_buffer_type_t buft);
    ANET_API bool anet_backend_offload_op(anet_backend_t backend, const struct anet_tensor * op);

    // asynchronous copy
    // the copy is performed after all the currently queued operations in backend_src
    // backend_dst will wait for the copy to complete before performing other operations
    // automatic fallback to sync copy if async is not supported
    ANET_API void anet_backend_tensor_copy_async(anet_backend_t backend_src, anet_backend_t backend_dst, const struct anet_tensor * src, struct anet_tensor * dst);

    ANET_API anet_backend_dev_t anet_backend_get_device(anet_backend_t backend);

    //
    // Events
    //

    ANET_API anet_backend_event_t anet_backend_event_new(anet_backend_dev_t device);
    ANET_API void                 anet_backend_event_free(anet_backend_event_t event);
    ANET_API void                 anet_backend_event_record(anet_backend_event_t event, anet_backend_t backend);
    ANET_API void                 anet_backend_event_synchronize(anet_backend_event_t event);
    ANET_API void                 anet_backend_event_wait(anet_backend_t backend, anet_backend_event_t event);

    //
    // Backend device
    //

    enum anet_backend_dev_type {
        // CPU device using system memory
        ANET_BACKEND_DEVICE_TYPE_CPU,
        // GPU device using dedicated memory
        ANET_BACKEND_DEVICE_TYPE_GPU,
        // integrated GPU device using host memory
        ANET_BACKEND_DEVICE_TYPE_IGPU,
        // accelerator devices intended to be used together with the CPU backend (e.g. BLAS or AMX)
        ANET_BACKEND_DEVICE_TYPE_ACCEL,
        // "meta" device wrapping multiple other devices for tensor parallelism
        ANET_BACKEND_DEVICE_TYPE_META,
    };

    // functionality supported by the device
    struct anet_backend_dev_caps {
        // asynchronous operations
        bool async;
        // pinned host buffer
        bool host_buffer;
        // creating buffers from host ptr
        bool buffer_from_host_ptr;
        // event synchronization
        bool events;
        // mmap is supported for loading
        bool mmap_support;
        // set_tensor_async from host memory can be ordered with the graph computation and can therefore be faster than a blocking write
        bool fast_async_host_input;
    };

    // all the device properties
    struct anet_backend_dev_props {
        // device name
        const char * name;
        // device description
        const char * description;
        // device free memory in bytes
        size_t memory_free;
        // device total memory in bytes
        size_t memory_total;
        // device type
        enum anet_backend_dev_type type;
        // device id
        //   for PCI devices, this should be the lower-case PCI bus id formatted as "domain:bus:device.function" (e.g. "0000:c1:00.0")
        //   if the id is unknown, this should be NULL
        const char * device_id;
        // device capabilities
        struct anet_backend_dev_caps caps;
    };

    ANET_API const char *                  anet_backend_dev_name(anet_backend_dev_t device);
    ANET_API const char *                  anet_backend_dev_description(anet_backend_dev_t device);
    ANET_API void                          anet_backend_dev_memory(anet_backend_dev_t device, size_t * free, size_t * total);
    ANET_API enum anet_backend_dev_type    anet_backend_dev_type(anet_backend_dev_t device);
    ANET_API void                          anet_backend_dev_get_props(anet_backend_dev_t device, struct anet_backend_dev_props * props);
    ANET_API anet_backend_reg_t            anet_backend_dev_backend_reg(anet_backend_dev_t device);
    ANET_API anet_backend_t                anet_backend_dev_init(anet_backend_dev_t device, const char * params);
    ANET_API anet_backend_buffer_type_t    anet_backend_dev_buffer_type(anet_backend_dev_t device);
    ANET_API anet_backend_buffer_type_t    anet_backend_dev_host_buffer_type(anet_backend_dev_t device);
    ANET_API anet_backend_buffer_t         anet_backend_dev_buffer_from_host_ptr(anet_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size);

    ANET_API bool                          anet_backend_dev_supports_op(anet_backend_dev_t device, const struct anet_tensor * op);
    ANET_API bool                          anet_backend_dev_supports_buft(anet_backend_dev_t device, anet_backend_buffer_type_t buft);
    ANET_API bool                          anet_backend_dev_offload_op(anet_backend_dev_t device, const struct anet_tensor * op);

    //
    // Backend (reg)
    //

    ANET_API const char *       anet_backend_reg_name(anet_backend_reg_t reg);
    ANET_API size_t             anet_backend_reg_dev_count(anet_backend_reg_t reg);
    ANET_API anet_backend_dev_t anet_backend_reg_dev_get(anet_backend_reg_t reg, size_t index);
    ANET_API void *             anet_backend_reg_get_proc_address(anet_backend_reg_t reg, const char * name);

    // Common functions that may be obtained using anet_backend_reg_get_proc_address

    // Context management and operations for faster communication between backends, used for tensor parallelism (meta backend)
    typedef void * (*anet_backend_comm_init_t)(anet_backend_t * backends, size_t n_backends);

    // Builds the communicator for the case where each rank is a separate process, so a process
    // owns one backend of the communicator rather than all of them.
    //
    // The caller provides bootstrap_callback, which moves bytes between the ranks before the
    // communicator exists. Each rank passes size bytes in send_buf, and recv_buf receives
    // world_size * size bytes in rank order. The backend decides what to exchange and how many
    // times to call it, and every rank must make the same calls in the same order.
    // comm_init_rank blocks until all world_size ranks have joined.
    typedef bool   (*anet_backend_comm_bootstrap_callback)(void * user_data, const void * send_buf, void * recv_buf, size_t size);
    typedef void * (*anet_backend_comm_init_rank_t)(anet_backend_t backend, int rank, int world_size, anet_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data);

    typedef void   (*anet_backend_comm_free_t)(void * comm_ctx);
    typedef bool   (*anet_backend_comm_allreduce_tensor_t)(void * comm_ctx, struct anet_tensor ** tensors);

    // Split buffer type for tensor parallelism (old)
    typedef anet_backend_buffer_type_t   (*anet_backend_split_buffer_type_t)(int main_device, const float * tensor_split);
    // Set the number of threads for the backend
    typedef void                         (*anet_backend_set_n_threads_t)(anet_backend_t backend, int n_threads);
    // Get the size of the work buffer that the backend keeps to compute the graph
    typedef size_t                       (*anet_backend_graph_work_size_t)(anet_backend_t backend, const struct anet_cgraph * cgraph);
    // Get additional buffer types provided by the device (returns a NULL-terminated array)
    typedef anet_backend_buffer_type_t * (*anet_backend_dev_get_extra_bufts_t)(anet_backend_dev_t device);
    // Preprocess a graph before scheduling, e.g. to prefetch supports_op results for all nodes so that later calls are cheap
    typedef void                         (*anet_backend_dev_graph_preprocess_t)(anet_backend_dev_t device, const struct anet_cgraph * graph);
    // Set the abort callback for the backend
    typedef void                         (*anet_backend_set_abort_callback_t)(anet_backend_t backend, anet_abort_callback abort_callback, void * abort_callback_data);
    // Get a list of feature flags supported by the backend (returns a NULL-terminated array)
    struct anet_backend_feature {
        const char * name;
        const char * value;
    };
    typedef struct anet_backend_feature * (*anet_backend_get_features_t)(anet_backend_reg_t reg);

    //
    // Backend registry
    //

    ANET_API void anet_backend_register(anet_backend_reg_t reg);

    ANET_API void anet_backend_device_register(anet_backend_dev_t device);

    // Backend (reg) enumeration
    ANET_API size_t             anet_backend_reg_count(void);
    ANET_API anet_backend_reg_t anet_backend_reg_get(size_t index);
    ANET_API anet_backend_reg_t anet_backend_reg_by_name(const char * name);

    // Device enumeration
    ANET_API size_t             anet_backend_dev_count(void);
    ANET_API anet_backend_dev_t anet_backend_dev_get(size_t index);
    ANET_API anet_backend_dev_t anet_backend_dev_by_name(const char * name);
    ANET_API anet_backend_dev_t anet_backend_dev_by_type(enum anet_backend_dev_type type);

    // Direct backend (stream) initialization
    // = anet_backend_dev_init(anet_backend_dev_by_name(name), params)
    ANET_API anet_backend_t anet_backend_init_by_name(const char * name, const char * params);
    // = anet_backend_dev_init(anet_backend_dev_by_type(type), params)
    ANET_API anet_backend_t anet_backend_init_by_type(enum anet_backend_dev_type type, const char * params);
    // = anet_backend_dev_init(anet_backend_dev_by_type(GPU) OR anet_backend_dev_by_type(CPU), NULL)
    ANET_API anet_backend_t anet_backend_init_best(void);

    // Load a backend from a dynamic library and register it
    ANET_API anet_backend_reg_t anet_backend_load(const char * path);
    // Unload a backend if loaded dynamically and unregister it
    ANET_API void               anet_backend_unload(anet_backend_reg_t reg);
    // Load all known backends from dynamic libraries
    ANET_API void               anet_backend_load_all(void);
    ANET_API void               anet_backend_load_all_from_path(const char * dir_path);

    //
    // Backend scheduler
    //

    // The backend scheduler allows for multiple backend devices to be used together
    // Handles compute buffer allocation, assignment of tensors to backends, and copying of tensors between backends
    // The backends are selected based on:
    // - the backend that supports the operation
    // - the location of the pre-allocated tensors (e.g. the weights)
    /*
      Example usage:

        // operations that use tensors allocated in a buffer with USAGE_WEIGHTS will be assigned
        // preferably to run on the same backend as the buffer
        anet_backend_buffer_set_usage(buf_weights, ANET_BACKEND_BUFFER_USAGE_WEIGHTS);

        sched = anet_backend_sched_new({backend_gpu, backend_gpu2, backend_cpu}, NULL, num_backends, ANET_DEFAULT_GRAPH_SIZE, false, true);

        // initialize buffers from a max size graph (optional)
        reserve_graph = build_graph(sched, max_batch_size);

        // manually assign nodes to a backend (optional, should not be needed in most cases)
        struct anet_tensor * node = anet_mul_mat(ctx, ...);
        anet_backend_sched_set_tensor_backend(sched, node, backend_gpu);

        anet_backend_sched_reserve(sched, reserve_graph);

        // compute
        graph = build_graph(sched); // the graph and its tensors are single-use in terms of allocation, multi-use in terms of computation
        for (int i = 0; i < 10; ++i) {
            anet_backend_sched_graph_compute(sched, graph); // on the first iteration the graph is allocated automatically
        }

        // if there are graph inputs:
        graph = build_graph(sched); // get a new graph that is not allocated (the metadata for the old graph is freed once anet_free is called)
        anet_backend_sched_reset(sched); // clear the allocation of the previous graph
        anet_backend_sched_alloc_graph(sched, graph); // explicitly allocate the new graph but do not execute it
        anet_backend_tensor_set(input_tensor, ...); // copy data to the newly allocated graph tensors
        anet_backend_sched_graph_compute(sched, graph); // execute the graph

        // as an alternative to the above it is also possible to assign the inputs to a dedicated context and
        // allocate them statically via anet_backend_alloc_ctx_tensors
    }
    */

    typedef struct anet_backend_sched * anet_backend_sched_t;

    // Evaluation callback for each node in the graph (set with anet_backend_sched_set_eval_callback)
    // when ask == true, the scheduler wants to know if the user wants to observe this node
    // this allows the scheduler to batch nodes together in order to evaluate them in a single call
    //
    // when ask == false, the scheduler is passing the node tensor to the user for observation
    // if the user returns false, the scheduler will cancel the graph compute
    //
    typedef bool (*anet_backend_sched_eval_callback)(struct anet_tensor * t, bool ask, void * user_data);

    // Callback while copying input weights of a split
    // if the user returns false the scheduler simply copies the entire weight
    // the callback is called only for input weights in host buffers
    // the callback is called after all non-weight inputs of the split have been copied
    // `src` is the tensor in the previous split
    // `dst` is the copy of `src` in the split
    // `graph` is the compute graph of the split
    typedef bool (*anet_backend_sched_copy_callback)(anet_backend_t backend, const struct anet_tensor * src, struct anet_tensor * dst, struct anet_cgraph * graph, void * user_data);

    // Callback when the buffers reserved for a graph are not sufficient and have to be reserved again
    // it happens on the graph allocation path and costs a synchronization of the backends
    // `sched` is the scheduler
    // `graph` is the compute graph being allocated
    // `backend_ids_changed` is true if the backend assignment of the graph nodes changed since the last allocation
    // `graph_size_changed` is true if the graph size changed since the last allocation
    typedef void (*anet_backend_sched_realloc_callback)(anet_backend_sched_t sched, struct anet_cgraph * graph, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // Initialize a backend scheduler, backends with low index are given priority over backends with high index
    // graph_size is the initial number of graph nodes, the scheduler grows to fit larger graphs
    ANET_API anet_backend_sched_t anet_backend_sched_new(anet_backend_t * backends, anet_backend_buffer_type_t * bufts, int n_backends, size_t graph_size, bool parallel, bool op_offload);
    ANET_API void                 anet_backend_sched_free(anet_backend_sched_t sched);

    // Initialize backend buffers from a measure graph
    ANET_API void                 anet_backend_sched_reserve_size(anet_backend_sched_t sched, struct anet_cgraph * measure_graph, size_t * sizes);
    ANET_API bool                 anet_backend_sched_reserve(anet_backend_sched_t sched, struct anet_cgraph * measure_graph); // returns success

    // Create a scheduler that allocates its graphs in the compute buffers of parent, the backends must use the same devices and buffer types
    // The buffers grow to fit the graphs of the parent and of all its children, see anet_gallocr_new_child
    // Schedulers that share buffers must not compute at the same time: the caller synchronizes one before the other uses the buffers
    ANET_API anet_backend_sched_t anet_backend_sched_new_child(anet_backend_sched_t parent, anet_backend_t * backends, anet_backend_buffer_type_t * bufts, int n_backends, size_t graph_size, bool parallel, bool op_offload);

    // Returns false if not allocated yet, or if a scheduler that uses the same buffers reallocated them since: build and allocate the graph again
    ANET_API bool                 anet_backend_sched_can_reuse(anet_backend_sched_t sched);

    ANET_API int                  anet_backend_sched_get_n_backends(anet_backend_sched_t sched);
    ANET_API anet_backend_t       anet_backend_sched_get_backend(anet_backend_sched_t sched, int i);

    // Get the number of splits of the last graph
    ANET_API int                  anet_backend_sched_get_n_splits(anet_backend_sched_t sched);
    ANET_API int                  anet_backend_sched_get_n_copies(anet_backend_sched_t sched);

    ANET_API anet_backend_buffer_type_t anet_backend_sched_get_buffer_type(anet_backend_sched_t sched, anet_backend_t backend);
    ANET_API size_t                     anet_backend_sched_get_buffer_size(anet_backend_sched_t sched, anet_backend_t backend);

    // The buffer size that all graphs given to anet_backend_sched_reserve_size need, those of schedulers that share the buffers included
    ANET_API size_t                     anet_backend_sched_get_measured_size(anet_backend_sched_t sched, anet_backend_t backend);
    // What the scheduler itself holds in host memory to plan a graph
    ANET_API size_t                     anet_backend_sched_get_host_size(anet_backend_sched_t sched);
    // What the backend allocates beside its buffers to compute the last graph, 0 if it does not tell
    ANET_API size_t                     anet_backend_sched_get_work_size(anet_backend_sched_t sched, anet_backend_t backend);

    ANET_API void                 anet_backend_sched_set_tensor_backend(anet_backend_sched_t sched, struct anet_tensor * node, anet_backend_t backend);
    ANET_API anet_backend_t       anet_backend_sched_get_tensor_backend(anet_backend_sched_t sched, struct anet_tensor * node);

    // Split graph without allocating it
    ANET_API void                 anet_backend_sched_split_graph(anet_backend_sched_t sched, struct anet_cgraph * graph);

    // Allocate and compute graph on the backend scheduler
    ANET_API bool                 anet_backend_sched_alloc_graph(anet_backend_sched_t sched, struct anet_cgraph * graph); // returns success
    ANET_API enum anet_status     anet_backend_sched_graph_compute(anet_backend_sched_t sched, struct anet_cgraph * graph);
    ANET_API enum anet_status     anet_backend_sched_graph_compute_async(anet_backend_sched_t sched, struct anet_cgraph * graph);
    ANET_API void                 anet_backend_sched_synchronize(anet_backend_sched_t sched);

    // Reset all assignments and allocators - must be called before changing the node backends or allocating a new graph.
    // This in effect deallocates all tensors that were previously allocated and leaves them with dangling pointers.
    // The correct way to use this API is to discard the deallocated tensors and create new ones.
    ANET_API void                 anet_backend_sched_reset(anet_backend_sched_t sched);

    // Set a callback to be called for each resulting node during graph compute
    ANET_API void                 anet_backend_sched_set_eval_callback(anet_backend_sched_t sched, anet_backend_sched_eval_callback callback, void * user_data);

    // Set a callback to be called when the inputs weights of a split are being copied
    ANET_API void                 anet_backend_sched_set_copy_callback(anet_backend_sched_t sched, anet_backend_sched_copy_callback callback, void * user_data);

    // Set a callback to be called when the compute buffers of a graph are being reallocated
    ANET_API void                 anet_backend_sched_set_realloc_callback(anet_backend_sched_t sched, anet_backend_sched_realloc_callback callback, void * user_data);

    //
    // Meta backend
    //

#define ANET_BACKEND_META_MAX_DEVICES 16

    enum anet_backend_meta_split_axis {
        // tensor split by tensor dimensions:
        ANET_BACKEND_SPLIT_AXIS_0 = 0,
        ANET_BACKEND_SPLIT_AXIS_1 = 1,
        ANET_BACKEND_SPLIT_AXIS_2 = 2,
        ANET_BACKEND_SPLIT_AXIS_3 = 3,

        ANET_BACKEND_SPLIT_AXIS_MIRRORED = 10, // all values on all backends
        ANET_BACKEND_SPLIT_AXIS_PARTIAL  = 11, // each backend has a partial sum
        ANET_BACKEND_SPLIT_AXIS_NONE     = 98, // the entire data is on a single device, effectively running without parallelization

        // for internal bookkeeping only:
        ANET_BACKEND_SPLIT_AXIS_UNKNOWN = 99,
    };
    ANET_API const char * anet_backend_meta_split_axis_name(enum anet_backend_meta_split_axis split_axis);

    struct anet_backend_meta_split_state {
        enum anet_backend_meta_split_axis axis;

        // for tensors with axis >= 0 && axis < ANET_MAX_DIMS:
        //   - each device has a slice of the tensor along the split axis
        //   - most tensors have n_segments == 1 and a contiguous slice of the tensor data
        //   - some tensors have an inhomogenenous data layout along the split axis,
        //     those tensors are divided into segments which are each individually split across devices
        //     (this usually happens when multiple tensors are fused into a single one)
        //   - ne has one entry per segment and device and that segment repeats nr times,
        //     in total when accounting for repetitions the segments add up to anet_tensor::ne for that axis,
        //     the outer/inner loops are over segments/devices like [seg0_dev0_r0, seg0_dev1_r0, seg0_dev0_r1, seg0_dev1_r1, seg1_dev0_r0, seg1_dev1_r0],
        //   - for example, a transformer may have a fused QKV matrix rather than 3 matrices, those would be 3 separate segments
        //     that each need to be split individually across devices so that each device gets a slice of Q, K, and V,
        //     the Q matrix can be larger than the K and V matrices so this can either be expressed as 3 segments or as 2 segments
        //     where the segment for K/V repeats twice
        // for tensors with axis == MIRRORED || axis == PARTIAL || axis == NONE:
        //   - n_segments == 1
        //   - nr[0] == 1
        // for tensors with axis == NONE:
        //   - ne[i] is nonzero if and only if the ith device holds the data
        int64_t  ne[16*ANET_BACKEND_META_MAX_DEVICES];
        uint32_t nr[16];
        uint32_t n_segments;
    };

    // function to assign split states for statically allocated tensors, compute tensor split states will be assigned to be compatible:
    typedef struct anet_backend_meta_split_state(*anet_backend_meta_get_split_state_t)(const struct anet_tensor * tensor, void * userdata);

    // create a new meta device from "simple" devices, meta buffer type/buffer/backend is then derived from this:
    // TODO: this looks a bit strange - a backend API creates a device. I think we should try
    //       express this as a backend registry functionality instead
    ANET_API anet_backend_dev_t anet_backend_meta_device(
        anet_backend_dev_t * devs, size_t n_devs, anet_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud);

    //
    // Utils
    //

    struct anet_backend_graph_copy {
        anet_backend_buffer_t buffer;
        struct anet_context * ctx_allocated;
        struct anet_context * ctx_unallocated;
        struct anet_cgraph * graph;
    };

    // Copy a graph to a different backend
    ANET_API struct anet_backend_graph_copy anet_backend_graph_copy(anet_backend_t backend, struct anet_cgraph * graph);
    ANET_API void                           anet_backend_graph_copy_free(struct anet_backend_graph_copy copy);

    typedef bool (*anet_backend_eval_callback)(int node_index, struct anet_tensor * t1, struct anet_tensor * t2, void * user_data);

    // Compare the output of two backends
    ANET_API bool anet_backend_compare_graph_backend(anet_backend_t backend1, anet_backend_t backend2, struct anet_cgraph * graph, anet_backend_eval_callback callback, void * user_data, struct anet_tensor const * const * test_nodes, size_t num_test_nodes);

    // Tensor initialization
    ANET_API enum anet_status anet_backend_tensor_alloc(anet_backend_buffer_t buffer, struct anet_tensor * tensor, void * addr);
    ANET_API enum anet_status anet_backend_view_init(struct anet_tensor * tensor);

    // CPU buffer types are always available
    ANET_API anet_backend_buffer_t      anet_backend_cpu_buffer_from_ptr(void * ptr, size_t size);
    ANET_API anet_backend_buffer_type_t anet_backend_cpu_buffer_type(void);

#ifdef  __cplusplus
}
#endif
