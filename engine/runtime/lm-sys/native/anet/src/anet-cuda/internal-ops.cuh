#include "common-context.cuh"

#include <atomic>
#include <memory>
#include <utility>
#include <vector>

// internal ops (custom ops without a function, see anet_custom_4d)

bool anet_cuda_internal_op_supported(const anet_tensor * op);

// false if the node is not an internal op of this backend
bool anet_cuda_op_internal(anet_backend_cuda_context & ctx, anet_tensor * dst);

// internal ops that run on side streams next to the nodes after them, per backend context
struct anet_cuda_internal_async {
    cudaStream_t streams[5] = {};
    cudaEvent_t  event      = nullptr;
    cudaEvent_t  event_call = nullptr; // the arguments of the last host call are in host memory

    std::vector<const anet_tensor *> fills; // copies that did not join yet, in turn on the first streams
    std::vector<const anet_tensor *> books; // book ops that did not join yet, on the stream after them
    std::vector<const anet_tensor *> calls; // host calls that did not join yet, on the last stream

    // a host call waits on a thread of the CUDA runtime until a thread of the application has called its function:
    // the thread that queues the graph, or the one that waits for the backend (see anet_cuda_internal_async_serve)
    struct host_request {
        anet_cuda_internal_async * as;
        void (*fn)(void *);
        void * user;
        std::atomic<int64_t> n_served{0};
    };
    std::vector<std::unique_ptr<host_request>>      requests; // of all the host calls of the context, the captured graphs keep them
    std::atomic<host_request *>                     pending{nullptr};
    std::vector<std::pair<host_request *, int64_t>> waits;    // of calls: n_served of the request after the call, -1 if the call is captured

    ~anet_cuda_internal_async();
};

// true while such an op did not join, a CUDA graph capture cannot end before
bool anet_cuda_internal_async_open(const anet_backend_cuda_context & ctx);

// before a node is computed: its stream waits for the side ops that the node depends on, for all of them if node is NULL
void anet_cuda_internal_async_join(anet_backend_cuda_context & ctx, const anet_tensor * node);

// true if the node reads the result of a side op that did not join yet
bool anet_cuda_internal_async_reads(const anet_backend_cuda_context & ctx, const anet_tensor * node);

// before the backend waits for its stream: call the functions of the host calls of the stream, until it is idle
void anet_cuda_internal_async_serve(anet_backend_cuda_context & ctx);

// reorder independent compute subgraphs (e.g. MoE shared experts) into open async windows so they overlap side-stream work
void anet_cuda_internal_async_reorder(anet_cgraph * cgraph);
