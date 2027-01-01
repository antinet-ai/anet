#pragma once

#include "lm.h"
#include "lm-graph.h"

#include <map>
#include <memory>
#include <functional>
#include <vector>

struct lm_ubatch;

class lm_batch_allocr;

class lm_io_write_i;
class lm_io_read_i;

struct lm_memory_params {
    // kv cache
    anet_type type_k;
    anet_type type_v;

    // use full-size SWA cache
    bool swa_full;

    lm_context_type ctx_type;

    lm_memory_t mem_other;

    // only simulate the memory allocations
    bool no_alloc;
};

// the tensor contexts and backend buffers of a memory instance
// with no_alloc, dummy buffers are attached instead of allocating the tensor data, so the memory use can still be measured
struct lm_memory_bufs {
    explicit lm_memory_bufs(bool no_alloc) : no_alloc(no_alloc) {}

    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    // returns the buffer, for logging
    anet_backend_buffer_t emplace(anet_context_ptr ctx, anet_backend_buffer_type_t buft, const char * name);

    // the memory used by the tensors: the buffer sizes, or the simulated sizes if no_alloc is set
    std::map<anet_backend_buffer_type_t, size_t> memory_breakdown() const;

    // allocate a single ctx buffer - for the memory instances that keep their own buffer layout
    static anet_backend_buffer_ptr alloc_buf(anet_context * ctx, anet_backend_buffer_type_t buft, bool no_alloc, const char * name);

    bool empty() const { return bufs.empty(); }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<anet_context_ptr, anet_backend_buffer_ptr>> bufs;

    const bool no_alloc;
};

enum lm_memory_status {
    LM_MEMORY_STATUS_SUCCESS = 0,
    LM_MEMORY_STATUS_NO_UPDATE,
    LM_MEMORY_STATUS_FAILED_PREPARE,
    LM_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
lm_memory_status lm_memory_status_combine(lm_memory_status s0, lm_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool lm_memory_status_is_fail(lm_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - lm_kv_cache_context
//   - lm_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is lm_memory_i::apply()
struct lm_memory_context_i {
    virtual ~lm_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // get the current ubatch
    virtual const lm_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual lm_memory_status get_status() const = 0;
};

using lm_memory_context_ptr = std::unique_ptr<lm_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct lm_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~lm_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the lm_memory_context_i::get_status() for the result
    // embd_all: keep all the tokens of a sequence in one ubatch (all tokens are output, or the attention is non-causal)
    virtual lm_memory_context_ptr init_batch(
            lm_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual lm_memory_context_ptr init_full() = 0;

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LM_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual lm_memory_context_ptr init_update(lm_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    // whether seq_rm can take any of the last tokens of a sequence out again and leave the memory as if they had
    // never been read. false where tokens are folded into a state: then only as many come out as the context keeps
    // earlier states for (n_rs_seq), and only those of the last ubatch
    virtual bool get_can_cut() const = 0;

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (lm_seq_id seq_id,                              lm_pos p0, lm_pos p1) = 0;
    virtual void seq_cp  (lm_seq_id seq_id_src, lm_seq_id seq_id_dst, lm_pos p0, lm_pos p1) = 0;
    virtual void seq_keep(lm_seq_id seq_id) = 0;
    virtual void seq_add (lm_seq_id seq_id,                              lm_pos p0, lm_pos p1, lm_pos shift) = 0;
    virtual void seq_div (lm_seq_id seq_id,                              lm_pos p0, lm_pos p1, int d) = 0;

    virtual lm_pos seq_pos_min(lm_seq_id seq_id) const = 0;
    virtual lm_pos seq_pos_max(lm_seq_id seq_id) const = 0;

    virtual std::map<anet_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    // what the memory holds in host memory beside its buffers once all of its cells are used
    virtual size_t host_size() const = 0;

    // number of layers whose K/V are in the --kv-offload-dir file
    virtual uint32_t n_layers_in_file() const { return 0; }

    //
    // state write/read
    //

    virtual void state_write(lm_io_write_i & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) const = 0;
    virtual void state_read (lm_io_read_i  & io, lm_seq_id seq_id = -1, lm_state_seq_flags flags = 0) = 0;
};

using lm_memory_ptr = std::unique_ptr<lm_memory_i>;
