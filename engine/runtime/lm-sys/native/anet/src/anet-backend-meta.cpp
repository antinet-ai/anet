#include "anet.h"
#include "anet-impl.h"
#include "anet-backend.h"
#include "anet-backend-impl.h"
#include "anet-alloc.h"
#include "anet-cpp.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

struct anet_backend_meta_device;
struct anet_backend_meta_buffer_type;
struct anet_backend_meta_buffer;
struct anet_backend_meta;

const char * anet_backend_meta_split_axis_name(enum anet_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case ANET_BACKEND_SPLIT_AXIS_0:
            return "0";
        case ANET_BACKEND_SPLIT_AXIS_1:
            return "1";
        case ANET_BACKEND_SPLIT_AXIS_2:
            return "2";
        case ANET_BACKEND_SPLIT_AXIS_3:
            return "3";
        case ANET_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case ANET_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case ANET_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case ANET_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            ANET_ABORT("fatal error");
    }
}

//
// meta backend device
//

struct anet_backend_meta_device_context {
    std::vector<anet_backend_dev_t>     simple_devs;
    anet_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;

    std::string name;
    std::string description;

    anet_backend_meta_device_context(
            std::vector<anet_backend_dev_t> simple_devs, anet_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) :
            simple_devs(std::move(simple_devs)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud) {
        name        = std::string("Meta(");
        description = std::string("Meta(");
        for (size_t i = 0; i < simple_devs.size(); i++) {
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += anet_backend_dev_name       (simple_devs[i]);
            description += anet_backend_dev_description(simple_devs[i]);
        }
        name        += ")";
        description += ")";
    }

    bool operator<(const anet_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud);
    }
};

static bool anet_backend_dev_is_meta(anet_backend_dev_t dev);

static const char * anet_backend_meta_device_get_name(anet_backend_dev_t dev) {
    ANET_ASSERT(anet_backend_dev_is_meta(dev));
    const anet_backend_meta_device_context * meta_dev_ctx = (const anet_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * anet_backend_meta_device_get_description(anet_backend_dev_t dev) {
    ANET_ASSERT(anet_backend_dev_is_meta(dev));
    const anet_backend_meta_device_context * meta_dev_ctx = (const anet_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void anet_backend_meta_device_get_memory(anet_backend_dev_t dev, size_t * free, size_t * total) {
    ANET_ASSERT(anet_backend_dev_is_meta(dev));
    const anet_backend_meta_device_context * meta_dev_ctx = (const anet_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (anet_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        anet_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

static enum anet_backend_dev_type anet_backend_meta_device_get_type(anet_backend_dev_t dev) {
    return ANET_BACKEND_DEVICE_TYPE_META;

    ANET_UNUSED(dev);
}

static void anet_backend_meta_device_get_props(anet_backend_dev_t dev, anet_backend_dev_props * props) {
    ANET_ASSERT(anet_backend_dev_is_meta(dev));
    const anet_backend_meta_device_context * meta_dev_ctx = (const anet_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = anet_backend_meta_device_get_name(dev);
    props->description = anet_backend_meta_device_get_description(dev);
    props->type        = anet_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    anet_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.
        /* .events                = */ false, // Not implemented.
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
    for (anet_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        anet_backend_dev_props tmp_props;
        anet_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                = props->caps.async                && tmp_props.caps.async;
        props->caps.host_buffer          = props->caps.host_buffer          && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr = props->caps.buffer_from_host_ptr && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events               = props->caps.events               && tmp_props.caps.events;
        props->caps.mmap_support         = props->caps.mmap_support         && tmp_props.caps.mmap_support;
    }
}

static anet_backend_t anet_backend_meta_device_init_backend(anet_backend_dev_t dev, const char * params);

static anet_backend_buffer_type_t anet_backend_meta_device_get_buffer_type(anet_backend_dev_t dev);

static anet_backend_buffer_type_t anet_backend_meta_device_get_host_buffer_type(anet_backend_dev_t dev);

static bool anet_backend_meta_device_supports_op(anet_backend_dev_t dev, const anet_tensor * op) {
    if (anet_flash_attn_ext_has_bias(op)) {
        return false;
    }

    ANET_ASSERT(anet_backend_dev_is_meta(dev));
    const anet_backend_meta_device_context * meta_dev_ctx = (const anet_backend_meta_device_context *) dev->context;
    return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
        [op](anet_backend_dev_t simple_dev) { return anet_backend_dev_supports_op(simple_dev, op); });
}

static bool anet_backend_meta_device_supports_buft(anet_backend_dev_t dev, anet_backend_buffer_type_t buft) {
    ANET_ASSERT(anet_backend_dev_is_meta(dev));
    anet_backend_dev_t dev_buft = anet_backend_buft_get_device(buft);
    if (!anet_backend_dev_is_meta(dev_buft)) {
        return false;
    }
    const anet_backend_meta_device_context * meta_dev_ctx      = (const anet_backend_meta_device_context *) dev->context;
    const anet_backend_meta_device_context * meta_buft_dev_ctx = (const anet_backend_meta_device_context *) dev_buft->context;
    if (meta_dev_ctx->simple_devs.size() != meta_buft_dev_ctx->simple_devs.size()) {
        return false;
    }
    for (size_t i = 0; i < meta_dev_ctx->simple_devs.size(); i++) {
        if (meta_dev_ctx->simple_devs[i] != meta_buft_dev_ctx->simple_devs[i]) {
            return false;
        }
    }
    return true;
}

static const anet_backend_device_i anet_backend_meta_device_iface = {
    /* .get_name             = */ anet_backend_meta_device_get_name,
    /* .get_description      = */ anet_backend_meta_device_get_description,
    /* .get_memory           = */ anet_backend_meta_device_get_memory,
    /* .get_type             = */ anet_backend_meta_device_get_type,
    /* .get_props            = */ anet_backend_meta_device_get_props,
    /* .init_backend         = */ anet_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ anet_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ anet_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ anet_backend_meta_device_supports_op,
    /* .supports_buft        = */ anet_backend_meta_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static bool anet_backend_dev_is_meta(anet_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == anet_backend_meta_device_iface.get_name;
}

static size_t anet_backend_meta_dev_n_devs(anet_backend_dev_t meta_dev) {
    ANET_ASSERT(anet_backend_dev_is_meta(meta_dev));
    const anet_backend_meta_device_context * meta_dev_ctx = (const anet_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->simple_devs.size();
}

static anet_backend_dev_t anet_backend_meta_dev_simple_dev(anet_backend_dev_t meta_dev, size_t index) {
    ANET_ASSERT(anet_backend_dev_is_meta(meta_dev));
    const anet_backend_meta_device_context * meta_dev_ctx = (const anet_backend_meta_device_context *) meta_dev->context;
    ANET_ASSERT(index < meta_dev_ctx->simple_devs.size());
    return meta_dev_ctx->simple_devs[index];
}

anet_backend_dev_t anet_backend_meta_device(
        anet_backend_dev_t * devs, size_t n_devs, anet_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    ANET_ASSERT(n_devs <= ANET_BACKEND_META_MAX_DEVICES);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<anet_backend_meta_device_context>>         ctxs;
    static std::map<anet_backend_meta_device_context, struct anet_backend_device> meta_devs;

    std::vector<anet_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    anet_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<anet_backend_meta_device_context>(ctx));

    struct anet_backend_device meta_dev = {
        /*iface  =*/ anet_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

//
// meta backend buffer type
//

struct anet_backend_meta_buffer_type_context {
    std::vector<anet_backend_buffer_type_t> simple_bufts;

    std::string name;

    anet_backend_meta_buffer_type_context(std::vector<anet_backend_buffer_type_t> simple_bufts) : simple_bufts(std::move(simple_bufts)) {
        name = "Meta(";
        for (size_t i = 0; i < simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += anet_backend_buft_name(simple_bufts[i]);
        }
        name += ")";
    }

    bool operator<(const anet_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

static size_t anet_backend_meta_buft_n_bufts(anet_backend_buffer_type_t meta_buft) {
    ANET_ASSERT(anet_backend_buft_is_meta(meta_buft));
    const anet_backend_meta_buffer_type_context * meta_buft_ctx = (const anet_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * anet_backend_meta_buffer_type_get_name(anet_backend_buffer_type_t buft) {
    ANET_ASSERT(anet_backend_buft_is_meta(buft));
    const anet_backend_meta_buffer_type_context * meta_buft_ctx = (const anet_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

static anet_backend_buffer_type_t anet_backend_meta_buft_simple_buft(anet_backend_buffer_type_t meta_buft, size_t index) {
    ANET_ASSERT(anet_backend_buft_is_meta(meta_buft));
    const anet_backend_meta_buffer_type_context * meta_buft_ctx = (const anet_backend_meta_buffer_type_context *) meta_buft->context;
    ANET_ASSERT(index < meta_buft_ctx->simple_bufts.size());
    return meta_buft_ctx->simple_bufts[index];
}

static anet_backend_buffer_t anet_backend_meta_buffer_type_alloc_buffer(anet_backend_buffer_type_t buft, size_t size);

static anet_backend_buffer_t anet_backend_meta_buffer_type_alloc_buffer_n(anet_backend_buffer_type_t buft, anet_tensor ** tensors, int n_tensors);

static size_t anet_backend_meta_buffer_type_get_alignment(anet_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = anet_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = anet_backend_buft_get_alignment(anet_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        ANET_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t anet_backend_meta_buffer_type_get_max_size(anet_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = anet_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, anet_backend_buft_get_max_size(anet_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

static size_t anet_backend_meta_buffer_type_get_alloc_size(anet_backend_buffer_type_t buft, const anet_tensor * tensor) {
    const size_t n_simple_bufts = anet_backend_meta_buft_n_bufts(buft);
    size_t max_alloc_size = 0;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alloc_size = anet_backend_buft_get_alloc_size(anet_backend_meta_buft_simple_buft(buft, i), tensor);
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

static bool anet_backend_meta_buffer_type_is_host(anet_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = anet_backend_meta_buft_n_bufts(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        if (!anet_backend_buft_is_host(anet_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

static const struct anet_backend_buffer_type_i anet_backend_meta_buffer_type_iface = {
    /* .get_name            = */ anet_backend_meta_buffer_type_get_name,
    /* .alloc_buffer        = */ anet_backend_meta_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ anet_backend_meta_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ anet_backend_meta_buffer_type_get_alignment,
    /* .get_max_size        = */ anet_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size      = */ anet_backend_meta_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ anet_backend_meta_buffer_type_is_host,
};

bool anet_backend_buft_is_meta(anet_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == anet_backend_meta_buffer_type_iface.get_name;
}

static anet_backend_buffer_type_t anet_backend_meta_device_get_buffer_type(anet_backend_dev_t dev) {
    static std::map<anet_backend_dev_t, struct anet_backend_buffer_type> meta_bufts;
    ANET_ASSERT(anet_backend_dev_is_meta(dev));
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            return &it->second;
        }
    }

    const size_t n_devs = anet_backend_meta_dev_n_devs(dev);
    std::vector<anet_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_bufts.push_back(anet_backend_dev_buffer_type(anet_backend_meta_dev_simple_dev(dev, i)));
    }
    anet_backend_meta_buffer_type_context * buft_ctx = new anet_backend_meta_buffer_type_context(simple_bufts);

    struct anet_backend_buffer_type meta_buft = {
        /*iface  =*/ anet_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

static anet_backend_buffer_type_t anet_backend_meta_device_get_host_buffer_type(anet_backend_dev_t dev) {
    ANET_ASSERT(anet_backend_dev_is_meta(dev));
    const anet_backend_meta_device_context * meta_dev_ctx = (const anet_backend_meta_device_context *) dev->context;

    anet_backend_buffer_type_t host_buft = nullptr;
    for (anet_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        anet_backend_buffer_type_t simple_host_buft = anet_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

//
// meta backend buffer
//

// Container to hold the tensor slices per simple anet backend buffer.
struct anet_backend_meta_simple_tensor_container {
    std::vector<anet_context_ptr> ctxs;
    std::map<const anet_tensor *, std::vector<anet_tensor *>> simple_tensors;

    anet_backend_meta_simple_tensor_container(const anet_init_params & params, const int n_simple) {
        ctxs.reserve(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs.emplace_back(anet_init(params));
        }
    }
    anet_backend_meta_simple_tensor_container() {}
};

struct anet_backend_meta_buffer_context {
    // FIXME
    // Most tensors can simply be stored statically in their own buffer.
    // Externally created views however also need a mapping to simple tensors but they use the buffer of the view source.
    // If external views are simply using that buffer they will slowly deplete its memory.
    // Current solution: rotating set of 2 "compute" containers to hold external views, works correctly for the runtime.
    // Long-term: tie the lifetime of external views to the meta backend executing the graph instead,
    //     currently not possible due to graph-external operations in the backend scheduler.
    anet_backend_meta_simple_tensor_container stc_static;
    anet_backend_meta_simple_tensor_container stc_compute[2];
    int stc_compute_index      = 0;
    int stc_compute_index_next = 0;
    std::vector<anet_backend_buffer_ptr> bufs;

    // FIXME
    // The size of the split state cache is unbounded and can theoretically grow infinitely large.
    // However, it is also expensive to build and clearing it on every rebuild in anet_backend_meta_graph_compute is too expensive.
    static constexpr size_t nbtc = ANET_TENSOR_SIZE - sizeof(anet_tensor::padding);
    std::map<std::pair<const anet_tensor *, bool>, std::pair<anet_backend_meta_split_state, char[nbtc]>> split_state_cache;

    int debug;

    anet_backend_meta_buffer_context(
            anet_backend_meta_simple_tensor_container & stc_static,
            anet_backend_meta_simple_tensor_container & stc_compute_0,
            anet_backend_meta_simple_tensor_container & stc_compute_1,
            const std::vector<anet_backend_buffer_t> & bufs)
            : stc_static(std::move(stc_static)), stc_compute{std::move(stc_compute_0), std::move(stc_compute_1)} {
        this->bufs.reserve(bufs.size());
        for (anet_backend_buffer_t buf : bufs) {
            this->bufs.emplace_back(buf);
        }
        const char * ANET_META_DEBUG = getenv("ANET_META_DEBUG");
        debug = ANET_META_DEBUG ? atoi(ANET_META_DEBUG) : 0;
    }

    anet_backend_meta_simple_tensor_container & get_simple_tensor_container(const anet_tensor * tensor) {
        if (stc_static.simple_tensors.find(tensor) != stc_static.simple_tensors.end()) {
            return stc_static;
        }
        return stc_compute[stc_compute_index];
    }
};

static void anet_backend_meta_buffer_free_buffer(anet_backend_buffer_t buffer) {
    ANET_ASSERT(anet_backend_buffer_is_meta(buffer));
    anet_backend_meta_buffer_context * buf_ctx = (anet_backend_meta_buffer_context *) buffer->context;
    delete buf_ctx;
}

static size_t anet_backend_meta_buffer_n_bufs(anet_backend_buffer_t meta_buf) {
    ANET_ASSERT(anet_backend_buffer_is_meta(meta_buf));
    anet_backend_meta_buffer_context * buf_ctx = (anet_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

static anet_backend_buffer_t anet_backend_meta_buffer_simple_buffer(anet_backend_buffer_t meta_buf, size_t index) {
    ANET_ASSERT(anet_backend_buffer_is_meta(meta_buf));
    anet_backend_meta_buffer_context * buf_ctx = (anet_backend_meta_buffer_context *) meta_buf->context;
    ANET_ASSERT(index < buf_ctx->bufs.size());
    return buf_ctx->bufs[index].get();
}

static struct anet_tensor * anet_backend_meta_buffer_simple_tensor(const struct anet_tensor * tensor, size_t index) {
    ANET_ASSERT(anet_backend_buffer_is_meta(tensor->buffer));
    anet_backend_meta_buffer_context * buf_ctx = (anet_backend_meta_buffer_context *) tensor->buffer->context;
    ANET_ASSERT(index < buf_ctx->bufs.size());

    anet_backend_meta_simple_tensor_container & stc = buf_ctx->get_simple_tensor_container(tensor);
    auto it = stc.simple_tensors.find(tensor);
    if (it == stc.simple_tensors.end()) {
        return nullptr;
    }
    return it->second[index];
}

// bytes spanned by all dims except skip_dim
static size_t anet_backend_meta_inner_extent(const struct anet_tensor * tensor, int skip_dim) {
    size_t extent = 0;
    for (int i = 0; i < ANET_MAX_DIMS; i++) {
        if (i != skip_dim && tensor->ne[i] > 1) {
            extent += (size_t) (tensor->ne[i] - 1) * tensor->nb[i];
        }
    }
    return extent;
}

// the view dim that holds the split axis of src, or -1
// all other dims of src and view must stay inside one slab of that axis
static int anet_backend_meta_view_slab_dim(const struct anet_tensor * view, const struct anet_tensor * src, int axis) {
    const size_t slab = src->nb[axis];
    if (anet_backend_meta_inner_extent(src, axis) >= slab) {
        return -1;
    }
    for (int dim = 0; dim < ANET_MAX_DIMS; dim++) {
        if (view->ne[dim] == src->ne[axis] && view->nb[dim] == slab) {
            return anet_backend_meta_inner_extent(view, dim) < slab ? dim : -1;
        }
    }
    return -1;
}

static struct anet_backend_meta_split_state anet_backend_meta_get_split_state(const struct anet_tensor * tensor, bool assume_sync);

static struct anet_backend_meta_split_state anet_backend_meta_get_split_state(
        anet_backend_meta_simple_tensor_container & stc, const struct anet_tensor * tensor, bool assume_sync) {
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for the runtime this currently does not manifest as a bug there.
    // However, in a broader anet context with arbitrary anet graphs this can lead to unexpected results.
    const size_t n_bufs = anet_backend_meta_buffer_n_bufs(tensor->buffer);
    anet_backend_meta_buffer_context * buf_ctx = (anet_backend_meta_buffer_context *) tensor->buffer->context;

    auto split_states_equal = [&](const anet_backend_meta_split_state & a, const anet_backend_meta_split_state & b) -> bool {
        if (a.axis != b.axis) {
            return false;
        }
        if (a.axis == ANET_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_bufs; j++) {
                if ((a.ne[j] == 0) != (b.ne[j] == 0)) {
                    return false;
                }
            }
            return true;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const std::vector<anet_backend_meta_split_state> & src_ss, bool scalar_only) -> anet_backend_meta_split_state {
        anet_backend_meta_split_state ret = {ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < ANET_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            // The first valid source sets the split state from the UNKNOWN default:
            if (ret.axis == ANET_BACKEND_SPLIT_AXIS_UNKNOWN) {
                ret = src_ss[i];
                continue;
            }
            // If after the first source there is an inconsistency, restore the UNKNOWN default and terminate the loop:
            if (!split_states_equal(src_ss[i], ret)) {
                ret = {ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                break;
            }
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < ANET_MAX_DIMS) {
            ret = {ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        ANET_ASSERT(ret.axis != ANET_BACKEND_SPLIT_AXIS_UNKNOWN);
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        ANET_ASSERT(src_ss[0].axis != ANET_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < ANET_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[2].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // ANET_OP_ADD_ID
        }
        ANET_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        const anet_backend_meta_split_axis concat_axis = anet_backend_meta_split_axis(anet_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < ANET_MAX_DIMS) {
            ANET_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < ANET_MAX_DIMS) {
            ANET_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        if (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {ANET_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
            anet_backend_meta_split_state ret = src_ss[0];
            ret.axis = ANET_BACKEND_SPLIT_AXIS_0;
            ret.nr[0] = 1;
            ret.n_segments = 1;
            return ret;
        }
        if (src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_0) {
            ANET_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return {assume_sync ? ANET_BACKEND_SPLIT_AXIS_MIRRORED : ANET_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= ANET_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < ANET_MAX_DIMS) {
            ANET_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return src_ss[0];
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= ANET_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < ANET_MAX_DIMS &&
                src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        ANET_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);
        //return {ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_reshape = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case ANET_BACKEND_SPLIT_AXIS_0:
            case ANET_BACKEND_SPLIT_AXIS_1:
            case ANET_BACKEND_SPLIT_AXIS_2:
            case ANET_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == anet_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {anet_backend_meta_split_axis(anet_n_dims(tensor) - 1), {0}, {1}, 1};
                    }
                    if (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {ANET_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < ANET_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {anet_backend_meta_split_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1};
                    }
                    if (base_ne_out > base_ne_in) {
                        ANET_ASSERT(src_ss[0].n_segments == 1);
                        ANET_ASSERT(src_ss[0].nr[0]      == 1);
                        return {anet_backend_meta_split_axis(dim), {0}, {1}, 1};
                    }
                }
                ANET_ABORT("shape mismatch for %s", anet_op_name(tensor->op));
            }
            case ANET_BACKEND_SPLIT_AXIS_MIRRORED:
            case ANET_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                ANET_ABORT("fatal error");
                //return {ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_cpy = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < ANET_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        const int axis = src_ss[0].axis;
        {
            // Keep the split axis when strides match; reshape is ambiguous across singleton dimensions.
            bool all_strides_the_same = true;
            for (int dim = 0; dim < ANET_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                return src_ss[0];
            }
        }
        if (anet_is_contiguous(tensor) && anet_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        if (!anet_is_permuted(tensor) && !anet_is_permuted(tensor->src[0]) && axis >= 0 && axis < ANET_MAX_DIMS-1) {
            for (int dim = 0; dim < ANET_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return {anet_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
            ANET_ABORT("fatal error");
        }
        // permuted view: split the view dim that spans the src split axis, other dims must be inside one element of it or outside the span
        if (anet_is_permuted(tensor) && !anet_is_permuted(tensor->src[0]) && axis >= 0 && axis < ANET_MAX_DIMS-1) {
            const size_t nb_axis = tensor->src[0]->nb[axis];
            const size_t nb_next = tensor->src[0]->nb[axis+1];
            for (int dim = 0; dim < ANET_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 || tensor->nb[dim] < nb_axis || tensor->nb[dim]*tensor->ne[dim] != nb_next) {
                    continue;
                }
                bool others_ok = true;
                for (int i = 0; i < ANET_MAX_DIMS; i++) {
                    if (i == dim || tensor->ne[i] == 1) {
                        continue;
                    }
                    others_ok = others_ok && (tensor->nb[i]*tensor->ne[i] <= tensor->nb[dim] || tensor->nb[i] % nb_next == 0);
                }
                if (others_ok) {
                    return {anet_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
        }
        if (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_PARTIAL) {
            return src_ss[0];
        }
        // a view that only regroups dims inside one slab of the split axis keeps the split,
        // the per-device strides are only rescaled above nb[axis] (e.g. the KV streams of a permuted q)
        if (axis >= 0 && axis < ANET_MAX_DIMS && tensor->view_offs == tensor->src[0]->view_offs) {
            const int dim = anet_backend_meta_view_slab_dim(tensor, tensor->src[0], axis);
            if (dim >= 0) {
                anet_backend_meta_split_state ret = src_ss[0];
                ret.axis = anet_backend_meta_split_axis(dim);
                return ret;
            }
        }
        ANET_ABORT("view of permuted tensor not implemented");
        //return {ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_permute = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case ANET_BACKEND_SPLIT_AXIS_0:
            case ANET_BACKEND_SPLIT_AXIS_1:
            case ANET_BACKEND_SPLIT_AXIS_2:
            case ANET_BACKEND_SPLIT_AXIS_3: {
                ANET_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {anet_backend_meta_split_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1};
            }
            case ANET_BACKEND_SPLIT_AXIS_MIRRORED:
            case ANET_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                ANET_ABORT("fatal error");
                //return {ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_transpose = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case ANET_BACKEND_SPLIT_AXIS_0:
            case ANET_BACKEND_SPLIT_AXIS_1: {
                ANET_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {anet_backend_meta_split_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1};
            }
            case ANET_BACKEND_SPLIT_AXIS_2:
            case ANET_BACKEND_SPLIT_AXIS_3:
            case ANET_BACKEND_SPLIT_AXIS_MIRRORED:
            case ANET_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                ANET_ABORT("fatal error");
                //return {ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_get_rows = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        if (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        ANET_ASSERT(src_ss[0].axis != ANET_BACKEND_SPLIT_AXIS_1);
        ANET_ASSERT(src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);
        ANET_ASSERT(split_states_equal(src_ss[0], src_ss[2]));
        return src_ss[0];
    };

    auto handle_rope = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        ANET_ASSERT(src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    auto handle_pad = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < ANET_MAX_DIMS) {
            ANET_ASSERT(tensor->op_params[2*src_ss[0].axis + 0] == 0);
            ANET_ASSERT(tensor->op_params[2*src_ss[0].axis + 1] == 0);
        }
        return src_ss[0];
    };

    auto handle_flash_attn_ext = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        ANET_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);
        // every device reads its K/V heads through the full row lists
        ANET_ASSERT(tensor->src[5] == nullptr || src_ss[5].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);

        if (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
            ANET_ASSERT(src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);
            ANET_ASSERT(src_ss[2].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);
            ANET_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);
            return {ANET_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        ANET_ASSERT(src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == ANET_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED;
        ANET_ASSERT(kv_split || kv_mirrored);
        ANET_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == ANET_BACKEND_SPLIT_AXIS_0);
        return {ANET_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
    };

    auto handle_lightning_indexer = [&](
            const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        for (size_t i = 0; i < 4; i++) {
            ANET_ASSERT(src_ss[i].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {ANET_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    auto handle_ssm_conv = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        if (src_ss[0].axis == src_ss[1].axis) {
            if (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_0) {
                return {ANET_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
            }
            if (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_1) {
                return {ANET_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const std::vector<anet_backend_meta_split_state> & src_ss) -> anet_backend_meta_split_state {
        // replay (src 6..9): the pending k, v and gates/betas are split by heads like k, v and g, n_rep is per seq
        const bool replay = tensor->src[6] != nullptr;
        if (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
            for (int i = 6; replay && i < 10; i++) {
                ANET_ASSERT(src_ss[i].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return src_ss[0];
        }
        if (replay) {
            ANET_ASSERT(src_ss[6].axis == ANET_BACKEND_SPLIT_AXIS_1);
            ANET_ASSERT(src_ss[7].axis == ANET_BACKEND_SPLIT_AXIS_1);
            ANET_ASSERT(src_ss[8].axis == ANET_BACKEND_SPLIT_AXIS_1);
            ANET_ASSERT(src_ss[9].axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        ANET_ASSERT(src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_1);
        ANET_ASSERT(src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_1);
        ANET_ASSERT(src_ss[2].axis == ANET_BACKEND_SPLIT_AXIS_1);
        ANET_ASSERT(src_ss[3].axis == ANET_BACKEND_SPLIT_AXIS_1);
        ANET_ASSERT(src_ss[4].axis == ANET_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        ANET_ASSERT(src_ss[5].axis == ANET_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == ANET_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == ANET_BACKEND_SPLIT_AXIS_0);
        return {ANET_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    auto calculate_split_state = [&]() -> anet_backend_meta_split_state {
        if (anet_nelements(tensor) == 0) {
            return {ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (anet_backend_buffer_get_usage(tensor->buffer) != ANET_BACKEND_BUFFER_USAGE_COMPUTE && tensor->view_src == nullptr) {
            anet_backend_dev_t dev = anet_backend_buft_get_device(anet_backend_buffer_get_type(tensor->buffer));
            const anet_backend_meta_device_context * dev_ctx = (const anet_backend_meta_device_context *) dev->context;
            anet_backend_meta_split_state ret = dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud);
            if (ret.axis >= 0 && ret.axis < ANET_MAX_DIMS) {
                const int64_t granularity = ret.axis == ANET_BACKEND_SPLIT_AXIS_0 ? anet_blck_size(tensor->type) : 1;
                int64_t ne_sum = 0;
                int64_t ne_dev[ANET_BACKEND_META_MAX_DEVICES] = {0};
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ANET_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                        const int64_t ne_sj = ret.ne[s*n_bufs + j] * ret.nr[s];
                        ne_sum += ne_sj;
                        ne_dev[j] += ne_sj;
                    }
                }
                ANET_ASSERT(ne_sum == tensor->ne[ret.axis]);
                // override split state with NONE if all data is on the same device:
                if (n_bufs > 1) {
                    size_t n_active_devs = 0;
                    size_t j_single = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        if (ne_dev[j] > 0) {
                            n_active_devs++;
                            j_single = j;
                        }
                    }
                    if (n_active_devs == 1) {
                        ret.axis = ANET_BACKEND_SPLIT_AXIS_NONE;
                        memset(ret.ne, 0, sizeof(ret.ne));
                        ret.ne[j_single] = 1;
                        ret.nr[0] = 1;
                        ret.n_segments = 1;
                    }
                }
            } else if (ret.axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED || ret.axis == ANET_BACKEND_SPLIT_AXIS_PARTIAL || ret.axis == ANET_BACKEND_SPLIT_AXIS_NONE) {
                ANET_ASSERT(ret.n_segments == 1);
                ANET_ASSERT(ret.nr[0] == 1);
            }
            return ret;
        }

        if (tensor->op == ANET_OP_NONE) {
            if (tensor->view_src != nullptr) {
                // full-tensor view created with anet_view_tensor (including scheduler alloc_dep nodes),
                // transparent for the split state regardless of any dummy src[] entries
                return anet_backend_meta_get_split_state(stc, tensor->view_src, assume_sync);
            }
            return {ANET_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        std::vector<anet_backend_meta_split_state> src_ss(ANET_MAX_SRC, {ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1});
        for (size_t i = 0; i < ANET_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            src_ss[i] = anet_backend_meta_get_split_state(stc, tensor->src[i], /*assume_sync =*/ true);
            ANET_ASSERT(src_ss[i].axis != ANET_BACKEND_SPLIT_AXIS_UNKNOWN);
        }

        bool has_none_axis = false;
        bool all_axes_none_or_mirrored = true;
        anet_backend_meta_split_state single_dev_ss = {ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < ANET_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (src_ss[i].axis == ANET_BACKEND_SPLIT_AXIS_NONE) {
                if (!has_none_axis) {
                    single_dev_ss = src_ss[i];
                    has_none_axis = true;
                } else if (!split_states_equal(src_ss[i], single_dev_ss)) {
                    all_axes_none_or_mirrored = false;
                    break;
                }
            } else if (src_ss[i].axis != ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
                all_axes_none_or_mirrored = false;
                break;
            }
        }
        if (has_none_axis) {
            // if at least one NONE, then all other sources must be NONE with same dev or MIRRORED:
            ANET_ASSERT(all_axes_none_or_mirrored);
            if (tensor->op == ANET_OP_MUL_MAT || tensor->op == ANET_OP_MUL_MAT_ID) {
                // the synchronization pattern is to sync and restore MIRRORED after 2 matrix multiplications,
                //   therefore if src1 is already NONE, then we should transition back to PARTIAL/MIRRORED
                if (src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_NONE && src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_NONE) {
                    return {assume_sync ? ANET_BACKEND_SPLIT_AXIS_MIRRORED : ANET_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
                }
            } else if (tensor->op == ANET_OP_CPY) {
                ANET_ASSERT(src_ss[1].axis == ANET_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == ANET_OP_SET_ROWS) {
                ANET_ASSERT(src_ss[2].axis == ANET_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == ANET_OP_SET || tensor->op == ANET_OP_ACC) {
                ANET_ASSERT(src_ss[0].axis == ANET_BACKEND_SPLIT_AXIS_NONE);
            }
            return single_dev_ss;
        }

        anet_backend_meta_split_state split_state;
        switch (tensor->op) {
            case ANET_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_ADD:
            case ANET_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case ANET_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_SUB:
            case ANET_OP_MUL:
            case ANET_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case ANET_OP_SQR:
            case ANET_OP_SQRT:
            case ANET_OP_LOG:
            case ANET_OP_SIN:
            case ANET_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case ANET_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_SUM_ROWS:
            case ANET_OP_CUMSUM:
            case ANET_OP_MEAN:
            case ANET_OP_ARGMAX:
            case ANET_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case ANET_OP_REPEAT:
            case ANET_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case ANET_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case ANET_OP_SILU_BACK:
            case ANET_OP_SIGMOID_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case ANET_OP_NORM:
            case ANET_OP_RMS_NORM:
            case ANET_OP_RMS_NORM_BACK:
            case ANET_OP_GROUP_NORM:
            case ANET_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case ANET_OP_MUL_MAT:
            case ANET_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat(src_ss);
            } break;
            case ANET_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case ANET_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case ANET_OP_CONT:
            case ANET_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case ANET_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case ANET_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case ANET_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case ANET_OP_GET_ROWS: {
                split_state = handle_get_rows(src_ss);
            } break;
            case ANET_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case ANET_OP_DIAG: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_SOFT_MAX:
            case ANET_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case ANET_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case ANET_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case ANET_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case ANET_OP_CONV_TRANSPOSE_1D:
            case ANET_OP_IM2COL:
            case ANET_OP_IM2COL_BACK:
            case ANET_OP_IM2COL_3D:
            case ANET_OP_CONV_2D:
            case ANET_OP_CONV_3D:
            case ANET_OP_CONV_2D_DW:
            case ANET_OP_CONV_TRANSPOSE_2D:
            case ANET_OP_POOL_1D:
            case ANET_OP_POOL_2D:
            case ANET_OP_POOL_2D_BACK:
            case ANET_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case ANET_OP_PAD_REFLECT_1D:
            case ANET_OP_ROLL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_ARANGE: {
                // no sources, every device computes the full range
                split_state = {ANET_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case ANET_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_ARGSORT:
            case ANET_OP_TOP_K: {
                split_state = handle_per_row(src_ss);
            } break;
            case ANET_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case ANET_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case ANET_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case ANET_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case ANET_OP_SSM_SCAN:
            case ANET_OP_WIN_PART:
            case ANET_OP_WIN_UNPART:
            case ANET_OP_GET_REL_POS:
            case ANET_OP_ADD_REL_POS:
            case ANET_OP_RWKV_WKV6:
            case ANET_OP_GATED_LINEAR_ATTN:
            case ANET_OP_RWKV_WKV7:
            case ANET_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case ANET_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case ANET_OP_DSV4_HC_COMB:
            case ANET_OP_DSV4_HC_PRE:
            case ANET_OP_DSV4_HC_POST:
            case ANET_OP_TOP_K_MASK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case ANET_OP_MAP_CUSTOM1:
            case ANET_OP_MAP_CUSTOM2:
            case ANET_OP_MAP_CUSTOM3:
            case ANET_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case ANET_OP_CROSS_ENTROPY_LOSS:
            case ANET_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case ANET_OP_OPT_STEP_ADAMW:
            case ANET_OP_OPT_STEP_SGD:
            case ANET_OP_GLU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            default: {
                ANET_ABORT("anet op not implemented: %s", anet_op_name(tensor->op));
                split_state = {ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            } break;
        }
        if (split_state.axis >= 0 && split_state.axis < ANET_MAX_DIMS) {
            bool first_src_split_by_axis = true;
            const size_t n_bufs = anet_backend_meta_buffer_n_bufs(tensor->buffer);

            for (size_t i = 0; i < ANET_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= ANET_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            ANET_ASSERT(split_state.ne[j] % div == 0);
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                    ANET_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        ANET_ASSERT(split_state.ne[j]*split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis]
                                                                 == sum * tensor->ne[split_state.axis]);
                    }
                }
                first_src_split_by_axis = false;
            }
            ANET_ASSERT(!first_src_split_by_axis);
        }
        return split_state;
    };

    const std::pair key = std::make_pair(tensor, assume_sync);
    auto it = buf_ctx->split_state_cache.find(key);
    if (it != buf_ctx->split_state_cache.end() && memcmp(it->second.second, (const char *) tensor, sizeof(it->second.second)) != 0) {
        buf_ctx->split_state_cache.clear();
        it = buf_ctx->split_state_cache.end();
    }

    if (it == buf_ctx->split_state_cache.end()) {
        buf_ctx->split_state_cache[key].first = calculate_split_state();
        memcpy(buf_ctx->split_state_cache[key].second, tensor, sizeof(buf_ctx->split_state_cache[key].second));
        if (buf_ctx->debug > 0) {
            std::string srcs_info;
            for (size_t i = 0; i < ANET_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                if (!srcs_info.empty()) {
                    srcs_info += ", ";
                }
                const anet_backend_meta_split_state split_state =
                        anet_backend_meta_get_split_state(tensor->src[i], true);
                ANET_ASSERT(split_state.n_segments == 1);
                const char * axis_name = anet_backend_meta_split_axis_name(split_state.axis);
                std::string ne_info;
                for (size_t j = 0; j < n_bufs; j++) {
                    if (!ne_info.empty()) {
                        ne_info += ", ";
                    }
                    ne_info += std::to_string(split_state.ne[j]) + "x" + std::to_string(split_state.nr[0]);
                }
                srcs_info += std::string(tensor->src[i]->name) + "[" + anet_op_name(tensor->src[i]->op) + ", " + axis_name + ", {" + ne_info + "}]";
            }
            std::string ne_info;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ne_info.empty()) {
                    ne_info += ", ";
                }
                const anet_backend_meta_split_state & ss = buf_ctx->split_state_cache[key].first;
                ne_info += std::to_string(ss.ne[j]) + "x" + std::to_string(ss.nr[0]);
            }
            ANET_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]\n", srcs_info.c_str(), tensor->name, anet_op_name(tensor->op),
                anet_backend_meta_split_axis_name(buf_ctx->split_state_cache[key].first.axis), ne_info.c_str());
        }
    }

    anet_backend_meta_split_state ret = buf_ctx->split_state_cache[key].first;
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < ANET_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        assert(ne_ret == tensor->ne[int(ret.axis)]);
    }
#endif // NDEBUG
    return ret;
}

static bool anet_backend_meta_is_host_view(const struct anet_tensor * tensor) {
    return anet_is_view(tensor) && anet_backend_buffer_is_host(tensor->view_src->buffer);
}

static struct anet_backend_meta_split_state anet_backend_meta_get_split_state(const struct anet_tensor * tensor, bool assume_sync) {
    // [TAG_META_HOST_VIEWS]
    // TODO: technically, this check should not be needed if the backend scheduler correctly prevents assigning
    //       such host-buffer views to the meta backend. figure out how to update the scheduler logic to achieve that
    if (!anet_backend_buffer_is_meta(tensor->buffer)) {
        ANET_ASSERT(anet_backend_meta_is_host_view(tensor));

        // the view is not allocated in the meta buffer, it is not split across the sub-devices
        return { ANET_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };
    }

    anet_backend_meta_buffer_context * buf_ctx = (anet_backend_meta_buffer_context *) tensor->buffer->context;
    return anet_backend_meta_get_split_state(buf_ctx->get_simple_tensor_container(tensor), tensor, assume_sync);
}

static void * anet_backend_meta_buffer_get_base(anet_backend_buffer_t buffer) {
    ANET_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}

static enum anet_status anet_backend_meta_buffer_init_tensor_impl(anet_backend_meta_simple_tensor_container & stc, anet_tensor * tensor) {
    ANET_ASSERT(anet_backend_buffer_is_meta(tensor->buffer));
    anet_backend_meta_buffer_context * buf_ctx = (anet_backend_meta_buffer_context *) tensor->buffer->context;
    const size_t n_simple_bufs = anet_backend_meta_buffer_n_bufs(tensor->buffer);

    const anet_backend_meta_split_state split_state = anet_backend_meta_get_split_state(stc, tensor, /*assume_sync =*/ true);
    ANET_ASSERT(anet_nelements(tensor) == 0 || split_state.axis != ANET_BACKEND_SPLIT_AXIS_UNKNOWN);
    ANET_ASSERT(split_state.n_segments <= 16);

    int split_dim = split_state.axis;

    std::vector<anet_tensor *> simple_tensors;
    simple_tensors.reserve(n_simple_bufs);
    for (size_t j = 0; j < n_simple_bufs; j++) {
        anet_context          * simple_ctx = stc.ctxs[j].get();
        anet_backend_buffer_t   simple_buf = buf_ctx->bufs[j].get();

        int64_t ne[ANET_MAX_DIMS];
        size_t  nb[ANET_MAX_DIMS];
        for (size_t k = 0; k < ANET_MAX_DIMS; k++) {
            ne[k] = tensor->ne[k];
            nb[k] = tensor->nb[k];
        }

        if (split_dim >= 0 && split_dim < ANET_MAX_DIMS) {
            // TODO: the following assert fails for lm-parallel even though the results are correct:
            // ANET_ASSERT(anet_is_contiguously_allocated(tensor));
            ne[split_dim] = 0;
            for (size_t s = 0; s < split_state.n_segments; s++) {
                ne[split_dim] += split_state.ne[s*n_simple_bufs + j] * split_state.nr[s];
            }
            for (int i = 0; i < ANET_MAX_DIMS; i++) {
                if (tensor->nb[i] > tensor->nb[split_dim]) {
                    nb[i] = tensor->nb[i] * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        } else if (split_dim == ANET_BACKEND_SPLIT_AXIS_NONE && split_state.ne[j] == 0) {
            for (int i = 0; i < ANET_MAX_DIMS; i++) {
                ne[i] = 0;
                nb[i] = 0;
            }
        }

        anet_tensor * t_ij = anet_new_tensor(simple_ctx, tensor->type, ANET_MAX_DIMS, ne);
        t_ij->op = tensor->op;
        for (int i = 0; i < ANET_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags = tensor->flags;
        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        anet_set_name(t_ij, tensor->name);
        t_ij->buffer = simple_buf;
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (t_ij->view_src != nullptr && anet_backend_buffer_is_meta(t_ij->view_src->buffer)) {
            t_ij->view_src = anet_backend_meta_buffer_simple_tensor(tensor->view_src, j);
            if (t_ij->view_offs > 0 && split_dim >= 0 && split_dim < ANET_MAX_DIMS) {
                ANET_ASSERT(tensor->ne[split_dim] != 0);
                const int split_dim_view_src = anet_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true).axis;
                ANET_ASSERT(split_dim_view_src >= 0 && split_dim_view_src < ANET_MAX_DIMS);

                // The offset can be internal to the data split, in those cases the view offset should not be scaled.
                // If however, the offset is larger than the data split then it needs to be scaled proportionally.
                bool split_internal_offset = t_ij->view_offs <= tensor->view_src->nb[split_dim_view_src];
                for (int i = 0; i < ANET_MAX_DIMS; i++) {
                    const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                    if (tensor->view_offs <= dim_size && dim_size < tensor->nb[split_dim]) {
                        split_internal_offset = true;
                        break;
                    }
                }
                if (!split_internal_offset) {
                    t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }
        // TODO: revisit once the graph allocator has been refactored, see
        anet_backend_buffer_t init_buf = simple_buf;
        if (t_ij->view_src != nullptr) {
            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
            // views inherit the source slice's concrete sub-buffer (issue 22197)
            if (tensor->view_src != nullptr && anet_backend_buffer_is_meta(tensor->view_src->buffer)
                    && t_ij->view_src->buffer != nullptr) {
                t_ij->buffer = t_ij->view_src->buffer;
                init_buf     = t_ij->view_src->buffer;
            }
        } else if (simple_buf != nullptr) {
            if (anet_backend_buffer_is_multi_buffer(simple_buf)) {
                ANET_ABORT("multi buffers are not supported by the meta backend");
            }
            t_ij->data = (char *) anet_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(anet_backend_buffer_get_base(tensor->buffer));
        }

        if (init_buf) {
            // the backend that owns the buffer will set .extra
            anet_backend_buffer_init_tensor(init_buf, t_ij);
        } else {
            t_ij->extra = tensor->extra;
        }

        for (int i = 0; i < ANET_MAX_SRC; i++) {
            t_ij->src[i] = tensor->src[i];
            if (tensor->src[i] == tensor) {
                t_ij->src[i] = t_ij;
            } else if (t_ij->src[i] != nullptr && anet_backend_buffer_is_meta(t_ij->src[i]->buffer)) {
                t_ij->src[i] = anet_backend_meta_buffer_simple_tensor(tensor->src[i], j);
            }
        }

        simple_tensors.push_back(t_ij);
    }

    if (split_state.axis == ANET_BACKEND_SPLIT_AXIS_NONE) {
        for (size_t j = 0; j < n_simple_bufs; j++) {
            if (split_state.ne[j] == 0) {
                simple_tensors[j]->flags &= ~ANET_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    // If one of the sources has a zero-sized slice, disable the computation:
    for (int i = 0; i < ANET_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr || !anet_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            continue;
        }

        const anet_backend_meta_split_state split_state_src = anet_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true);
        if (split_state_src.axis == ANET_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (split_state_src.ne[j] == 0) {
                    simple_tensors[j]->flags &= ~ANET_TENSOR_FLAG_COMPUTE;
                }
            }
            continue;
        }
        if (split_state_src.axis < 0 || split_state_src.axis >= ANET_MAX_DIMS) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            int64_t ne_sum = 0;
            for (size_t s = 0; s < split_state_src.n_segments; s++) {
                ne_sum += split_state_src.ne[s*n_simple_bufs + j] * split_state_src.nr[s];
            }
            if (ne_sum == 0) {
                simple_tensors[j]->flags &= ~ANET_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    if (tensor->extra != nullptr) {
        // - anet_tensor::extra can hold arbitrary data
        // - the CUDA backend stores a pointer to a scratch tensor
        // - this is NOT the case in general so casting anet_tensor::extra is also not valid in general
        // - however, because stc.simple_tensors only uses valid pointers as keys this is safe to do here
        auto it = stc.simple_tensors.find((const anet_tensor *) tensor->extra);
        if (it != stc.simple_tensors.end()) {
            const anet_tensor * extra_meta = (const anet_tensor *) tensor->extra;
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (simple_tensors[j]->extra == nullptr) {
                    simple_tensors[j]->extra = it->second[j];
                    if (extra_meta->extra == tensor && it->second[j]->extra == nullptr) {
                        it->second[j]->extra = simple_tensors[j];
                    }
                }
            }
        }
    }

    stc.simple_tensors[tensor] = simple_tensors;

    return ANET_STATUS_SUCCESS;
}

static enum anet_status anet_backend_meta_buffer_init_tensor(anet_backend_buffer_t buffer, anet_tensor * tensor) {
    ANET_ASSERT(anet_backend_buffer_is_meta(buffer));
    anet_backend_meta_buffer_context * buf_ctx = (anet_backend_meta_buffer_context *) buffer->context;
    buf_ctx->stc_compute_index = buf_ctx->stc_compute_index_next;
    return anet_backend_meta_buffer_init_tensor_impl(buf_ctx->get_simple_tensor_container(tensor), tensor);
}

static void anet_backend_meta_buffer_memset_tensor(
        anet_backend_buffer_t buffer, anet_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const size_t n_bufs = anet_backend_meta_buffer_n_bufs(buffer);
    const anet_backend_meta_split_state split_state =
            anet_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    ANET_ASSERT(anet_is_contiguous(tensor) || split_state.axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        ANET_ASSERT(split_state.axis >= 0 && split_state.axis < ANET_MAX_DIMS);
        ANET_ASSERT(split_state.nr[0] != 0);
        ANET_ASSERT(tensor->ne[3] == 1);

        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == ANET_BACKEND_SPLIT_AXIS_0) {
            ANET_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            ANET_ASSERT(offset % row_stride == 0);
            ANET_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            ANET_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = anet_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                        ANET_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        for (int64_t row = 0; row < row_count; row++) {
                            anet_backend_tensor_memset(simple_tensor, value,
                                    simple_offsets[j] + (row_start + row)*simple_tensor->nb[1], nbytes);
                        }
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            return;
        }

        ANET_ASSERT(split_state.axis == ANET_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        ANET_ASSERT(offset % row_stride == 0);
        ANET_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        ANET_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    for (int64_t row = 0; row < row_count; row++) {
                        anet_backend_tensor_memset(simple_tensor, value,
                                simple_offsets[j] + (row_start + row)*simple_tensor->nb[2], nbytes);
                    }
                    simple_offsets[j] += nbytes;
                }
            }
        }
        return;
    }

    switch (split_state.axis) {
        case ANET_BACKEND_SPLIT_AXIS_0:
        case ANET_BACKEND_SPLIT_AXIS_1:
        case ANET_BACKEND_SPLIT_AXIS_2: {
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            ANET_ASSERT(offset % chunk_size_full == 0);
            ANET_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        / chunk_size_full;
            const int64_t i_stop  = (offset + size) / chunk_size_full;
            for (size_t j = 0; j < n_bufs; j++) {
                anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size == 0) {
                    continue;
                }
                for (int64_t i = i_start; i < i_stop; i++) {
                    anet_backend_tensor_memset(simple_tensor, value, i*chunk_size, chunk_size);
                }
            }
        } break;
        case ANET_BACKEND_SPLIT_AXIS_PARTIAL: {
            ANET_ASSERT(value == 0);
            [[fallthrough]];
        }
        case ANET_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                anet_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        case ANET_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                    anet_backend_tensor_memset(simple_tensor, value, offset, size);
                }
            }
        } break;
        default: {
            ANET_ABORT("fatal error");
        }
    }
}

static void anet_backend_meta_buffer_set_tensor(anet_backend_buffer_t buffer, anet_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_bufs = anet_backend_meta_buffer_n_bufs(buffer);
    const anet_backend_meta_split_state split_state = anet_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    ANET_ASSERT(anet_is_contiguous(tensor) || split_state.axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        ANET_ASSERT(split_state.axis >= 0 && split_state.axis < ANET_MAX_DIMS);
        ANET_ASSERT(split_state.nr[0] != 0);
        ANET_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == ANET_BACKEND_SPLIT_AXIS_0) {
            ANET_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            ANET_ASSERT(offset % row_stride == 0);
            ANET_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            ANET_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = anet_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                        ANET_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        anet_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            ANET_ASSERT(offset_data*row_count == size);
            return;
        }
        ANET_ASSERT(split_state.axis == ANET_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        ANET_ASSERT(offset % row_stride == 0);
        ANET_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        ANET_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    anet_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        ANET_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case ANET_BACKEND_SPLIT_AXIS_0:
        case ANET_BACKEND_SPLIT_AXIS_1:
        case ANET_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            ANET_ASSERT(offset % chunk_size_full == 0);
            ANET_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                anet_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            ANET_ASSERT(offset_j == chunk_size_full);
        } break;
        case ANET_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                anet_backend_tensor_set(simple_tensor, data, offset, size);
            }
        } break;
        case ANET_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                    anet_backend_tensor_set(simple_tensor, data, offset, size);
                }
            }
        } break;
        case ANET_BACKEND_SPLIT_AXIS_PARTIAL: {
            ANET_ASSERT(tensor->type == ANET_TYPE_F32);
            ANET_ASSERT(offset % sizeof(float) == 0);
            ANET_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                anet_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            ANET_ABORT("fatal error");
        }
    }
}

static void anet_backend_meta_buffer_get_tensor(anet_backend_buffer_t buffer, const anet_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_bufs = anet_backend_meta_buffer_n_bufs(buffer);
    const anet_backend_meta_split_state split_state = anet_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    ANET_ASSERT(anet_is_contiguous(tensor) || split_state.axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        ANET_ASSERT(split_state.axis >= 0 && split_state.axis < ANET_MAX_DIMS);
        ANET_ASSERT(split_state.nr[0] != 0);
        ANET_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == ANET_BACKEND_SPLIT_AXIS_0) {
            ANET_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            ANET_ASSERT(offset % row_stride == 0);
            ANET_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            ANET_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = anet_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        const anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                        ANET_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        anet_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            ANET_ASSERT(offset_data*row_count == size);
            return;
        }
        ANET_ASSERT(split_state.axis == ANET_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        ANET_ASSERT(offset % row_stride == 0);
        ANET_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        ANET_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    anet_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        ANET_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case ANET_BACKEND_SPLIT_AXIS_0:
        case ANET_BACKEND_SPLIT_AXIS_1:
        case ANET_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            ANET_ASSERT(offset % chunk_size_full == 0);
            ANET_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++){
                const anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                anet_backend_tensor_get_2d(simple_tensor, (char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            ANET_ASSERT(offset_j == chunk_size_full);
        } break;
        case ANET_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            const anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, 0);
            anet_backend_tensor_get(simple_tensor, data, offset, size);
        } break;
        case ANET_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    const anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                    anet_backend_tensor_get(simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            ANET_ABORT("fatal error");
        }
    }
}

static void anet_backend_meta_buffer_clear(anet_backend_buffer_t buffer, uint8_t value) {
    const size_t n_buffers = anet_backend_meta_buffer_n_bufs(buffer);
    for (size_t i = 0; i < n_buffers; i++) {
        anet_backend_buffer_clear(anet_backend_meta_buffer_simple_buffer(buffer, i), value);
    }
}

static void anet_backend_meta_buffer_reset(anet_backend_buffer_t buffer) {
    ANET_ASSERT(anet_backend_buffer_is_meta(buffer));
    anet_backend_meta_buffer_context * buf_ctx = (anet_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        anet_backend_buffer_reset(anet_backend_meta_buffer_simple_buffer(buffer, i));
    }
}

static const anet_backend_buffer_i anet_backend_meta_buffer_iface = {
    /* .free_buffer     = */ anet_backend_meta_buffer_free_buffer,
    /* .get_base        = */ anet_backend_meta_buffer_get_base,
    /* .init_tensor     = */ anet_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ anet_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ anet_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ anet_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ anet_backend_meta_buffer_clear,
    /* .reset           = */ anet_backend_meta_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

bool anet_backend_buffer_is_meta(anet_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == anet_backend_meta_buffer_iface.free_buffer;
}

void anet_backend_meta_buffer_set_usage(anet_backend_buffer_t buffer, enum anet_backend_buffer_usage usage) {
    ANET_ASSERT(anet_backend_buffer_is_meta(buffer));
    anet_backend_meta_buffer_context * buf_ctx = (anet_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        if (buf_ctx->bufs[i]) {
            anet_backend_buffer_set_usage(buf_ctx->bufs[i].get(), usage);
        }
    }
}

static anet_backend_buffer_t anet_backend_meta_buffer_type_alloc_buffer(anet_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = anet_backend_meta_buft_n_bufts(buft);

    const anet_init_params params = {
        /*.mem_size   =*/ 1024*1024*anet_tensor_overhead(), // FIXME
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    anet_backend_meta_simple_tensor_container stc_static;
    anet_backend_meta_simple_tensor_container stc_compute_0(params, n_simple_bufts);
    anet_backend_meta_simple_tensor_container stc_compute_1(params, n_simple_bufts);

    size_t max_size = 0;
    std::vector<anet_backend_buffer_t> bufs;
    bufs.reserve(n_simple_bufts);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        bufs.push_back(anet_backend_buft_alloc_buffer(anet_backend_meta_buft_simple_buft(buft, i), size));
        ANET_ASSERT(bufs.back() != nullptr);
        max_size = std::max(max_size, anet_backend_buffer_get_size(bufs.back()));
    }
    anet_backend_meta_buffer_context * buf_ctx = new anet_backend_meta_buffer_context(stc_static, stc_compute_0, stc_compute_1, bufs);

    return anet_backend_buffer_init(buft, anet_backend_meta_buffer_iface, buf_ctx, max_size);
}

static anet_backend_buffer_t anet_backend_meta_buffer_type_alloc_buffer_n(anet_backend_buffer_type_t buft, anet_tensor ** tensors, int n_tensors) {
    const size_t n_simple_bufts = anet_backend_meta_buft_n_bufts(buft);

    constexpr size_t compute_headroom = 16; // Maximum number of views per statically allocated tensor that can be created between evals.
    constexpr size_t compute_headroom_min = 256; // A buffer with few tensors can still get many views, e.g. a KV cache shared by many layers.
    const anet_init_params params_static = {
        /*.mem_size   =*/ n_tensors * anet_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    const anet_init_params params_compute = {
        /*.mem_size   =*/ std::max(compute_headroom * n_tensors, compute_headroom_min) * anet_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    anet_backend_meta_simple_tensor_container stc_static   (params_static,  n_simple_bufts);
    anet_backend_meta_simple_tensor_container stc_compute_0(params_compute, n_simple_bufts);
    anet_backend_meta_simple_tensor_container stc_compute_1(params_compute, n_simple_bufts);

    std::vector<anet_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    anet_backend_meta_buffer_context * meta_buf_ctx = new anet_backend_meta_buffer_context(stc_static, stc_compute_0, stc_compute_1, bufs);

    anet_backend_buffer_t meta_buf = anet_backend_buffer_init(buft, anet_backend_meta_buffer_iface, meta_buf_ctx, 0);
    for (int i = 0; i < n_tensors; i++) {
        anet_tensor * t = tensors[i];
        t->buffer = meta_buf;
        anet_backend_meta_buffer_init_tensor_impl(meta_buf_ctx->stc_static, t);
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    for (size_t i = 0; i < n_simple_bufts; i++) {
        anet_context * ctx = meta_buf_ctx->stc_static.ctxs[i].get();
        anet_backend_buffer_type_t simple_buft = anet_backend_meta_buft_simple_buft(buft, i);

        // If a anet_context only has zero-sized tensors, anet_backend_alloc_ctx_tensors_from_buft returns NULL.
        // For those edge cases, allocate a dummy buffer instead.
        bool any_nonzero_slice = false;
        for (anet_tensor * t = anet_get_first_tensor(ctx); t != nullptr; t = anet_get_next_tensor(ctx, t)) {
            if (anet_nelements(t) != 0) {
                any_nonzero_slice = true;
                break;
            }
        }
        if (any_nonzero_slice) {
            meta_buf_ctx->bufs[i].reset(anet_backend_alloc_ctx_tensors_from_buft(ctx, simple_buft));
        } else {
            meta_buf_ctx->bufs[i].reset(anet_backend_buft_alloc_buffer(simple_buft, 0));
            for (anet_tensor * t = anet_get_first_tensor(ctx); t != nullptr; t = anet_get_next_tensor(ctx, t)) {
                t->buffer = meta_buf_ctx->bufs[i].get();
            }
        }
        ANET_ASSERT(meta_buf_ctx->bufs[i]);
        meta_buf->size = std::max(meta_buf->size, anet_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));
    }
    return meta_buf;
}

//
// meta backend
//

static anet_guid_t anet_backend_meta_guid() {
    static anet_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

struct anet_backend_meta_context {
    struct cgraph_config {
        anet_cgraph * cgraph_main = nullptr;
        int           offset      = 0; // Node offset vs. original graph

        std::vector<anet_cgraph *> cgraphs_aux;
    };
    struct backend_config {
        anet_backend_t backend;

        std::vector<cgraph_config>           cgraphs;
        std::vector<anet_tensor *>           nodes;
        std::vector<anet_backend_buffer_ptr> bufs;

        backend_config(anet_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };
    std::string                 name;
    std::vector<backend_config> backend_configs;
    anet_context_ptr            ctx;
    std::vector<anet_cgraph *>  cgraphs_aux;
    std::vector<anet_tensor *>  nodes_aux;
    size_t                      n_reduce_steps;
    int                         max_nnodes    = 0;
    size_t                      max_tmp_size  = 0;
    size_t                      max_subgraphs = 0;
    size_t                      n_subgraphs   = 0;
    uint64_t                    uid           = 0;

    void *                               comm_ctx       = nullptr;
    anet_backend_comm_allreduce_tensor_t comm_allreduce = nullptr;

    anet_backend_meta_context(anet_backend_dev_t meta_dev, const char * params) {
        const size_t n_devs = anet_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = std::ceil(std::log2(n_devs));
        name = "Meta(";
        std::vector<anet_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        for (size_t i = 0; i < n_devs; i++) {
            anet_backend_dev_t simple_dev = anet_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += anet_backend_dev_name(simple_dev);
            simple_backends.push_back(anet_backend_dev_init(simple_dev, params));
            backend_configs.emplace_back(simple_backends.back(), n_reduce_steps);
        }
        name += ")";

        if (n_devs > 1) {
            anet_backend_comm_init_t comm_init = (anet_backend_comm_init_t) anet_backend_reg_get_proc_address(
                anet_backend_dev_backend_reg(anet_backend_get_device(simple_backends[0])), "anet_backend_comm_init");
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
            }
        }
        if (comm_ctx != nullptr) {
            comm_allreduce = (anet_backend_comm_allreduce_tensor_t)
                anet_backend_reg_get_proc_address(anet_backend_dev_backend_reg(
                    anet_backend_get_device(simple_backends[0])), "anet_backend_comm_allreduce_tensor");
            ANET_ASSERT(comm_allreduce != nullptr);
        }
    }

    ~anet_backend_meta_context() {
        if (comm_ctx != nullptr) {
            anet_backend_comm_free_t comm_free = (anet_backend_comm_free_t) anet_backend_reg_get_proc_address(
                anet_backend_dev_backend_reg(anet_backend_get_device(backend_configs[0].backend)), "anet_backend_comm_free");
            ANET_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        for (auto & bc : backend_configs) {
            anet_backend_free(bc.backend);
        }
    }
};

static const char * anet_backend_meta_get_name(anet_backend_t backend) {
    ANET_ASSERT(anet_backend_is_meta(backend));
    const anet_backend_meta_context * backend_ctx = (const anet_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void anet_backend_meta_free(anet_backend_t backend) {
    ANET_ASSERT(anet_backend_is_meta(backend));
    anet_backend_meta_context * backend_ctx = (anet_backend_meta_context *) backend->context;
    delete backend_ctx;
    delete backend;
}

static void anet_backend_meta_set_tensor_async(anet_backend_t backend, anet_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_backends = anet_backend_meta_n_backends(backend);
    ANET_ASSERT(offset == 0);
    ANET_ASSERT(anet_is_contiguous(tensor));

    const anet_backend_meta_split_state split_state = anet_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    ANET_ASSERT(split_state.n_segments == 1);
    ANET_ASSERT(split_state.nr[0]      == 1);

    switch (split_state.axis) {
        case ANET_BACKEND_SPLIT_AXIS_0:
        case ANET_BACKEND_SPLIT_AXIS_1:
        case ANET_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            ANET_ASSERT(offset % chunk_size_full == 0);
            ANET_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                anet_backend_t simple_backend = anet_backend_meta_simple_backend(backend, j);
                anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                anet_backend_tensor_set_2d_async(simple_backend, simple_tensor, (const char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            ANET_ASSERT(offset_j == chunk_size_full);
        } break;
        case ANET_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                anet_backend_tensor_set_async(
                    anet_backend_meta_simple_backend(backend, j), anet_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            }
        } break;
        case ANET_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    anet_backend_tensor_set_async(
                        anet_backend_meta_simple_backend(backend, j), anet_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
                }
            }
        } break;
        default: {
            ANET_ABORT("fatal error");
        }
    }
}

static void anet_backend_meta_get_tensor_async(anet_backend_t backend, const anet_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_backends = anet_backend_meta_n_backends(backend);
    ANET_ASSERT(offset == 0);
    ANET_ASSERT(anet_is_contiguous(tensor));

    const anet_backend_meta_split_state split_state = anet_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    ANET_ASSERT(split_state.n_segments == 1);
    ANET_ASSERT(split_state.nr[0]      == 1);

    switch (split_state.axis) {
        case ANET_BACKEND_SPLIT_AXIS_0:
        case ANET_BACKEND_SPLIT_AXIS_1:
        case ANET_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            ANET_ASSERT(offset % chunk_size_full == 0);
            ANET_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                anet_backend_t simple_backend = anet_backend_meta_simple_backend(backend, j);
                const anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                anet_backend_tensor_get_2d_async(simple_backend, simple_tensor, (char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            ANET_ASSERT(offset_j == chunk_size_full);
        } break;
        case ANET_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            anet_backend_t simple_backend = anet_backend_meta_simple_backend(backend, 0);
            const anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, 0);
            anet_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        case ANET_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    anet_backend_t simple_backend = anet_backend_meta_simple_backend(backend, j);
                    const anet_tensor * simple_tensor = anet_backend_meta_buffer_simple_tensor(tensor, j);
                    anet_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            ANET_ABORT("fatal error");
        }
    }
}

static void anet_backend_meta_synchronize(anet_backend_t backend) {
    const size_t n_backends = anet_backend_meta_n_backends(backend);
    for (size_t i = 0; i < n_backends; i++) {
        anet_backend_synchronize(anet_backend_meta_simple_backend(backend, i));
    }
}

static enum anet_status anet_backend_meta_graph_compute(anet_backend_t backend, struct anet_cgraph * cgraph) {
    ANET_ASSERT(cgraph->grads == nullptr);
    const size_t n_backends = anet_backend_meta_n_backends(backend);
    anet_backend_meta_context * backend_ctx = (anet_backend_meta_context *) backend->context;

    // If the previous cgraph had a defined UID it can be used to skip rebuilding the subgraphs per simple backend.
    const bool needs_rebuild = (cgraph->uid == 0) || (cgraph->uid != backend_ctx->uid);

    bool max_nnodes_raised = false;
    if (cgraph->n_nodes > backend_ctx->max_nnodes) {
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            bcj.nodes.resize(cgraph->n_nodes);
            bcj.cgraphs.resize(cgraph->n_nodes);
        }
        backend_ctx->max_nnodes = cgraph->n_nodes;
        max_nnodes_raised = true;
        assert(needs_rebuild);
    }

    if (needs_rebuild) {
        std::set<anet_backend_buffer_t> used_buffers;
        for (int i = 0; i < cgraph->n_leafs; i++) {
            if (anet_backend_buffer_is_meta(cgraph->leafs[i]->buffer)) {
                used_buffers.emplace(cgraph->leafs[i]->buffer);
            }
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const anet_tensor * node = cgraph->nodes[i];
            if (anet_backend_buffer_is_meta(node->buffer)) {
                used_buffers.emplace(node->buffer);
            }
            // The sources also need to be considered: the scheduler can allocate views of them that are not nodes of this graph,
            //     e.g. the alloc_dep nodes for the weights, which would otherwise never be freed.
            for (int j = 0; j < ANET_MAX_SRC; j++) {
                const anet_tensor * src = node->src[j];
                if (src != nullptr && anet_backend_buffer_is_meta(src->buffer)) {
                    used_buffers.emplace(src->buffer);
                }
            }
        }
        for (anet_backend_buffer_t buf : used_buffers) {
            anet_backend_meta_buffer_context * buf_ctx = (anet_backend_meta_buffer_context *) buf->context;
            buf_ctx->stc_compute_index_next = buf_ctx->stc_compute_index ^ 1;
            anet_backend_meta_simple_tensor_container & stc = buf_ctx->stc_compute[buf_ctx->stc_compute_index_next];
            for (anet_context_ptr & ctx : stc.ctxs) {
                anet_reset(ctx.get());
            }
            stc.simple_tensors.clear();
        }
        size_t n_subgraphs  = 0;
        size_t max_tmp_size = 0;

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];

            for (int i = 0; i < cgraph->n_nodes; i++) {
                anet_tensor * node = cgraph->nodes[i];
                if (!anet_backend_buffer_is_meta(node->buffer)) {
                    // [TAG_META_HOST_VIEWS]
                    ANET_ASSERT(anet_backend_meta_is_host_view(node));

                    // keep the node as is, mapping it to a simple tensor is not possible
                    bcj.nodes[i] = node;
                    continue;
                }
                bcj.nodes[i] = anet_backend_meta_buffer_simple_tensor(node, j);
                ANET_ASSERT(bcj.nodes[i]);
            }
        }

        {
            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                anet_tensor * node = cgraph->nodes[id];
                int32_t n_used = anet_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        anet_tensor * next = cgraph->nodes[id+1];
                        if (anet_backend_meta_get_split_state(next, false).axis != ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        for (int s = 0; s < ANET_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (anet_backend_meta_get_split_state(next->src[s], false).axis != ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                // Chain of MULs with MIRRORED src[1], returns false at the end of the graph
                auto absorb_muls = [&]() -> bool {
                    while (true) {
                        skip_unrelated();
                        if (id + 1 >= cgraph->n_nodes) {
                            return false;
                        }
                        anet_tensor * next = cgraph->nodes[id+1];
                        if (next->op == ANET_OP_MUL && next->src[0] == node &&
                                anet_backend_meta_get_split_state(next->src[1], false).axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
                            node = next;
                            id++;
                            idr = id;
                            n_used = anet_node_get_use_count(cgraph, id);
                        } else {
                            return true;
                        }
                    }
                };

                // MULs before the PARTIAL bias (e.g. a per-expert weight scale): sum_j(s*p_j + b/n) == s*sum_j(p_j) + b
                if (!absorb_muls()) {
                    return idr;
                }
                {
                    anet_tensor * next = cgraph->nodes[id+1];
                    if (next->op == ANET_OP_ADD_ID && next->src[0] == node &&
                            anet_backend_meta_get_split_state(next->src[1], false).axis == ANET_BACKEND_SPLIT_AXIS_PARTIAL &&
                            anet_backend_meta_get_split_state(next->src[2], false).axis == ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = anet_node_get_use_count(cgraph, id);
                    }
                }
                if (!absorb_muls()) {
                    return idr;
                }

                if (n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    anet_tensor * next = cgraph->nodes[id+1];
                    if (next->op != ANET_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            anet_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                {
                    anet_tensor * next = cgraph->nodes[id+1];
                    if (next->op != ANET_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || anet_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    anet_tensor * next = cgraph->nodes[id+1];
                    if (next->op != ANET_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || anet_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            auto get_i_delayed = [&](const int i) -> int {
                const int i_delayed = get_i_delayed_branch(i);
                anet_tensor * node = cgraph->nodes[i_delayed];

                if (anet_node_get_use_count(cgraph, i_delayed) != 1) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    anet_tensor * next = cgraph->nodes[id];
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < ANET_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    if (next->view_src != nullptr && next->view_src->op == ANET_OP_NONE && anet_backend_buffer_is_host(next->view_src->buffer)) {
                        continue;
                    }
                    if (anet_backend_meta_get_split_state(next, false).axis != ANET_BACKEND_SPLIT_AXIS_PARTIAL) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    anet_tensor * other = cgraph->nodes[i_other_delayed];
                    if (anet_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    anet_tensor * sum = cgraph->nodes[i_other_delayed + 1];
                    if (sum->op != ANET_OP_ADD ||
                            !anet_are_same_shape(node, other) || node->type != other->type || sum->type != node->type ||
                            !((sum->src[0] == node && sum->src[1] == other) ||
                              (sum->src[0] == other && sum->src[1] == node)) ||
                            anet_backend_meta_get_split_state(sum, false).axis != ANET_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return i_delayed;
                    }

                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        const bool compute       = bcj.nodes[i]->flags       & ANET_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = bcj.nodes[i_other]->flags & ANET_TENSOR_FLAG_COMPUTE;
                        if (compute != compute_other) {
                            return i_delayed;
                        }
                    }
                    return i_other_delayed + 1;
                }
                return i_delayed;
            };

            int i_start = 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                anet_tensor * node = cgraph->nodes[i];
                if (node->view_src != nullptr && node->view_src->op == ANET_OP_NONE && anet_backend_buffer_is_host(node->view_src->buffer)) {
                    continue;
                }
                const anet_backend_meta_split_state split_state = anet_backend_meta_get_split_state(node, /*assume_sync =*/ false);
                if (split_state.axis == ANET_BACKEND_SPLIT_AXIS_PARTIAL) {
                    max_tmp_size = std::max(max_tmp_size, anet_nbytes(node));
                }
                const bool new_subgraph = i + 1 == cgraph->n_nodes || split_state.axis == ANET_BACKEND_SPLIT_AXIS_PARTIAL;
                if (!new_subgraph) {
                    continue;
                }

                const int i_delayed = get_i_delayed(i);

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
                // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
                //     its compute flag disabled and thus gets its data zeroed out.
                // If the AllReduce is delayed then the dependent nodes until that point also need to have their compute flag disabled,
                //     while unrelated nodes skipped over by get_i_delayed must keep their compute flag intact.
                if (i_delayed > i) {
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        if ((bcj.nodes[i]->flags & ANET_TENSOR_FLAG_COMPUTE) == 0) {
                            std::set<const anet_tensor *> disabled;
                            disabled.insert(bcj.nodes[i]);
                            for (int ii = i + 1; ii <= i_delayed; ii++) {
                                anet_tensor * node_ii = bcj.nodes[ii];
                                if ((node_ii->flags & ANET_TENSOR_FLAG_COMPUTE) == 0) {
                                    disabled.insert(node_ii);
                                    continue;
                                }
                                bool depends = node_ii->view_src != nullptr && disabled.count(node_ii->view_src);
                                for (int s = 0; !depends && s < ANET_MAX_SRC; s++) {
                                    if (node_ii->src[s] != nullptr && disabled.count(node_ii->src[s])) {
                                        depends = true;
                                    }
                                }
                                if (depends) {
                                    node_ii->flags &= ~ANET_TENSOR_FLAG_COMPUTE;
                                    disabled.insert(node_ii);
                                }
                            }
                        }
                    }
                }

                i = i_delayed;

                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[n_subgraphs].offset = i_start;
                }
                n_subgraphs++;
                i_start = i + 1;
            }
            ANET_ASSERT(i_start == cgraph->n_nodes);
        }

        backend_ctx->uid         = cgraph->uid;
        backend_ctx->n_subgraphs = n_subgraphs;

        if (max_tmp_size > backend_ctx->max_tmp_size) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->n_reduce_steps; i++) {
                    bcj.bufs[i].reset(anet_backend_alloc_buffer(bcj.backend, max_tmp_size));
                }
            }
            backend_ctx->max_tmp_size = max_tmp_size;
        }

        if (max_nnodes_raised || n_subgraphs > backend_ctx->max_subgraphs) {
            backend_ctx->max_subgraphs = std::max(backend_ctx->max_subgraphs, n_subgraphs);
            const size_t n_nodes_per_device = 3 * backend_ctx->n_reduce_steps; // tmp + ADD (+zeroing) graph per step and device
            const size_t n_cgraphs_per_device = 2 * backend_ctx->n_reduce_steps; // ADD ( + zeroing) graph per step and device
            const size_t mem_per_device_graphs_main = backend_ctx->max_subgraphs*anet_graph_overhead_custom(backend_ctx->max_nnodes, cgraph->grads);
            const size_t mem_per_device_graphs_aux = n_cgraphs_per_device*backend_ctx->max_subgraphs*anet_graph_overhead_custom(1, cgraph->grads);
            const size_t mem_per_device_nodes_aux = n_nodes_per_device*backend_ctx->max_subgraphs*anet_tensor_overhead();
            const anet_init_params params = {
                /*.mem_size   =*/ n_backends * (mem_per_device_graphs_main + mem_per_device_graphs_aux + mem_per_device_nodes_aux),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            backend_ctx->ctx.reset(anet_init(params));
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->max_subgraphs; i++) {
                    bcj.cgraphs[i].cgraph_main = anet_new_graph_custom(backend_ctx->ctx.get(), backend_ctx->max_nnodes, /*grads =*/ false);
                }
            }
            backend_ctx->cgraphs_aux.resize(n_backends*n_cgraphs_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->cgraphs_aux.size(); k++) {
                backend_ctx->cgraphs_aux[k] = anet_new_graph_custom(backend_ctx->ctx.get(), 1, cgraph->grads);
            }
            backend_ctx->nodes_aux.resize(n_backends*n_nodes_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->nodes_aux.size(); k++) {
                backend_ctx->nodes_aux[k] = anet_new_tensor_1d(backend_ctx->ctx.get(), ANET_TYPE_F32, 1);
            }
        }

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                anet_cgraph * cgraph_ij = bcj.cgraphs[i_graph].cgraph_main;
                const size_t i_node_start = bcj.cgraphs[i_graph].offset;
                const size_t i_node_stop = i_graph + 1 < n_subgraphs ? bcj.cgraphs[i_graph + 1].offset : cgraph->n_nodes;
                cgraph_ij->n_nodes = i_node_stop - i_node_start;
                anet_hash_set_reset(&cgraph_ij->visited_hash_set);
                for (size_t i_node = i_node_start; i_node < i_node_stop; i_node++) {
                    anet_tensor * node_ij = bcj.nodes[i_node];
                    cgraph_ij->nodes[i_node - i_node_start] = node_ij;
                    const size_t hash_pos_orig = anet_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i_node]);
                    const size_t hash_pos_ij = anet_hash_insert(&cgraph_ij->visited_hash_set, node_ij);
                    cgraph_ij->use_counts[hash_pos_ij] = cgraph->use_counts[hash_pos_orig];
                }
                cgraph_ij->uid = anet_graph_next_uid();
            }
        }
    }

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](anet_tensor * t) -> anet_tensor * {
        anet_tensor * ret = backend_ctx->nodes_aux[ina++];
        memset(ret, 0, sizeof(anet_tensor));
        ret->op   = ANET_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < ANET_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](anet_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        anet_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        if (!buf_ptr || anet_backend_buffer_get_size(buf_ptr.get()) < backend_ctx->max_tmp_size) {
            buf_ptr.reset(anet_backend_alloc_buffer(bcj.backend, backend_ctx->max_tmp_size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = anet_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> anet_cgraph * {
        anet_cgraph * ret = backend_ctx->cgraphs_aux[iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](size_t i) -> anet_status {
        std::vector<anet_cgraph *> step_cgraphs(n_backends, nullptr);

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            anet_tensor * node = bcj.cgraphs[i].cgraph_main->nodes[bcj.cgraphs[i].cgraph_main->n_nodes - 1];
            if (node->flags & ANET_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            if (anet_nelements(node) > 0) {
                anet_tensor * node_zero = get_node_aux(node);
                node_zero->op = ANET_OP_FILL;
                node_zero->src[0] = node; // only used for the shape, the data is not read
                anet_set_op_params_f32(node_zero, 0, 0.0f);
                node_zero->data = node->data;
                node_zero->buffer = node->buffer;
                node_zero->flags |= ANET_TENSOR_FLAG_COMPUTE;

                step_cgraphs[j] = get_cgraph_aux();
                step_cgraphs[j]->nodes[0] = node_zero;
                step_cgraphs[j]->n_nodes = 1;
                const anet_status status = anet_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != ANET_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];

            anet_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            anet_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            ANET_ASSERT(anet_is_contiguous(node_src));
            ANET_ASSERT(anet_is_contiguous(node_dst));

            anet_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            anet_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);

            anet_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = ANET_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= ANET_TENSOR_FLAG_COMPUTE;
            anet_backend_view_init(node_red);

            anet_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const anet_status status = anet_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != ANET_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const anet_status status = anet_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != ANET_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];

            anet_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            anet_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            anet_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_dst);
        }

        return ANET_STATUS_SUCCESS;
    };


    for (size_t i = 0; i < backend_ctx->n_subgraphs; i++) {
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            const anet_status status = anet_backend_graph_compute_async(bcj.backend, bcj.cgraphs[i].cgraph_main);
            if (status != ANET_STATUS_SUCCESS) {
                return status;
            }
        }

        if (n_backends > 1 && i < backend_ctx->n_subgraphs - 1) {
            bool backend_allreduce_success = false;
            if (backend_ctx->comm_ctx) {
                std::vector<anet_tensor *> nodes;
                nodes.reserve(n_backends);
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    anet_cgraph * cgraph_ij = bcj.cgraphs[i].cgraph_main;
                    nodes.push_back(cgraph_ij->nodes[cgraph_ij->n_nodes-1]);
                }
                backend_allreduce_success = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, nodes.data());
            }

            if (!backend_allreduce_success) {
                const anet_status status = allreduce_fallback(i);
                if (status != ANET_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
    }
    return ANET_STATUS_SUCCESS;
}

static void anet_backend_meta_graph_optimize(
        anet_backend_t backend, struct anet_cgraph * cgraph, struct anet_backend_graph_optimize_params * params) {
    ANET_ASSERT(anet_backend_is_meta(backend));
    const size_t n_backends = anet_backend_meta_n_backends(backend);
    if (n_backends == 0) {
        return;
    }

    anet_backend_t simple_0 = anet_backend_meta_simple_backend(backend, 0);
    auto graph_optimize_0 = simple_0->iface.graph_optimize;
    if (graph_optimize_0 == nullptr) {
        return;
    }

    for (size_t j = 1; j < n_backends; j++) {
        if (anet_backend_meta_simple_backend(backend, j)->iface.graph_optimize != graph_optimize_0) {
            return;
        }
    }

    graph_optimize_0(simple_0, cgraph, params);
}

static const anet_backend_i anet_backend_meta_i = {
    /* .get_name                = */ anet_backend_meta_get_name,
    /* .free                    = */ anet_backend_meta_free,
    /* .set_tensor_async        = */ anet_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ anet_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ anet_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ anet_backend_meta_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ anet_backend_meta_graph_optimize,
};

bool anet_backend_is_meta(anet_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == anet_backend_meta_i.get_name;
}

static anet_backend_t anet_backend_meta_device_init_backend(anet_backend_dev_t dev, const char * params) {
    anet_backend_meta_context * backend_ctx = new anet_backend_meta_context(dev, params);

    anet_backend_t backend = new struct anet_backend;
    backend->guid    = anet_backend_meta_guid();
    backend->iface   = anet_backend_meta_i;
    backend->device  = dev;
    backend->context = backend_ctx;
    return backend;
}

size_t anet_backend_meta_n_backends(anet_backend_t meta_backend) {
    ANET_ASSERT(anet_backend_is_meta(meta_backend));
    const anet_backend_meta_context * backend_ctx = (const anet_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

anet_backend_t anet_backend_meta_simple_backend(anet_backend_t meta_backend, size_t index) {
    ANET_ASSERT(anet_backend_is_meta(meta_backend));
    const anet_backend_meta_context * backend_ctx = (const anet_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}
