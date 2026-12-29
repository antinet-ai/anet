#pragma once

#include "anet-backend.h"

#include <map>
#include <memory>
#include <vector>

struct lm_model;
struct llm_graph_context;
struct lm_test_moe_cache_borrow_info;
struct lm_test_moe_cache_host_info;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct lm_moe_cache_layer {
    int32_t       il;
    anet_tensor * up_exps;
    anet_tensor * gate_exps;
    anet_tensor * down_exps;
    anet_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    bool          biases;            // the gate or up projection of the experts has a bias
};

// the lookup of the selected experts of a layer in the MoE cache, see lm_moe_cache::build_lookup
struct lm_moe_cache_lookup {
    int32_t       il      = -1;
    anet_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    anet_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr

    // two passes: slots has -1 for the experts that are copied to the cache within the graph, slots_miss has their slots and -1 for the others
    // the first pass reads the cache while the experts are copied, the second pass follows the copies
    anet_tensor * slots_miss = nullptr;

    // [n_expert_used, n_tokens] misses of a lookup within the graph that the cache computes from the host experts while the graph runs,
    // -1 for the other experts, or nullptr
    anet_tensor * host_ids = nullptr;
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using lm_moe_cache_build_experts_t = anet_tensor * (*)(anet_tensor * cur, anet_tensor * ids, anet_tensor * mm_ids, bool cached, void * user_data);

enum lm_moe_cache_scale {
    LM_MOE_CACHE_SCALE_WEIGHT,
    LM_MOE_CACHE_SCALE_INPUT,
    LM_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of MoE layers in CPU memory (host or other CPU buffers) in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
// for small ubatches the device does both within the graph, if it implements the ops and can read the host experts
// with a CPU share it then also calls the host from within the graph for the misses it leaves to the CPU, which are computed while the device computes the others
class lm_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // host_size is a host RAM tier between the cache and the model files, its misses are read into it (with direct I/O when it is on)
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    lm_moe_cache(const lm_model & model, bool no_alloc, const std::vector<anet_backend_t> & backends, const std::vector<anet_backend_buffer_type_t> & bufts, size_t size, float cpu_share, size_t host_size);
    ~lm_moe_cache();

    // true if some experts are in a CPU buffer that is not host memory: they can only be read from the cache
    static bool required(const lm_model & model);

    // the experts of w in the cache of the device of layer il, nullptr if w is not cached there
    // for borrowed layers, the banks of the graph being built, nullptr if it has none
    anet_tensor * get_experts(const anet_tensor * w, int32_t il) const;

    // the experts of w in the caches of all devices
    std::vector<anet_tensor *> get_experts_all(const anet_tensor * w) const;

    // a matmul that reads the cached experts of w runs on the device of the cache
    // unlike weights, the banks in a compute buffer do not keep the matmul on their device
    void set_matmul_backend(const llm_graph_context & g, anet_tensor * mm, const anet_tensor * w, int32_t il) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    lm_moe_cache_lookup build_lookup(const llm_graph_context & g, const lm_moe_cache_layer & layer, anet_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    anet_tensor * build_experts(const llm_graph_context & g, const lm_moe_cache_lookup & lookup,
            anet_tensor * cur, anet_tensor * selected_experts, lm_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    anet_tensor * get_scales(const anet_tensor * w, lm_moe_cache_scale kind, int32_t il) const;

    // anet_backend_sched copy callback, returns false if src is not a slot map
    bool copy(anet_backend_t backend, const anet_tensor * src, anet_tensor * dst, anet_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(anet_backend_t backend, const anet_tensor * w, anet_tensor * dst, int64_t e, int64_t last);

    // for large batches: upload size bytes at offset of the host experts w to the copy dst of w, from the host tier, which this also fills, or queued with direct I/O
    // returns false if neither is used for w
    bool upload_experts(anet_backend_t backend, const anet_tensor * w, anet_tensor * dst, size_t offset, size_t size);

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(anet_backend_t backend);

    std::map<anet_backend_buffer_type_t, size_t> memory_breakdown() const;

    // fill the empty slots of every group with whole layers, front to back, until each group is full, once, after borrowing
    // LM_MOE_CACHE_WARMUP=0 disables it
    void warmup();

    // borrowing: each device caches its last layers in the part of its compute buffer that only the large ubatches use
    // the graphs of small ubatches have the banks as their first tensors, the large ubatches overwrite them

    // the largest ubatch that copies no host experts to a device, 0 if none
    uint32_t borrow_n_tokens() const;

    // the same for one device of a model, before a cache exists: 0 also if the device cannot lend its compute buffer (see borrow_backends)
    static uint32_t borrow_n_tokens(const lm_model & model, anet_backend_dev_t dev);

    // the host experts that a cache of the model would cache, before a cache exists (see lm_model_moe_cache_host_experts_size)
    static size_t host_experts_size(const lm_model & model);

    // the devices that can lend their compute buffer
    std::vector<anet_backend_t> borrow_backends() const;

    // borrow up to size bytes of the compute buffer of the device, once per context
    // plan_only: nothing moves to the compute buffer, borrow_size gives what would (for a model that is loaded without allocations)
    void borrow(anet_backend_t backend, size_t size, bool plan_only = false);
    bool borrow_active() const;

    // size of the experts that the compute buffer of a device holds, nullptr for all the devices
    size_t borrow_size(anet_backend_dev_t dev) const;

    // the banks must be filled again, e.g. a graph without them used the compute buffer
    void borrow_invalidate();

    // add the banks to the graph of a small ubatch (decoder: not an encoder graph)
    void build_borrow(const llm_graph_context & g, bool decoder) const;

    lm_test_moe_cache_borrow_info borrow_info(anet_backend_dev_t dev) const;
    lm_test_moe_cache_host_info host_info() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using lm_moe_cache_ptr = std::unique_ptr<lm_moe_cache>;
