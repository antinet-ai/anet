#pragma once

#include "lm.h"

#include "lm-impl.h"
#include "lm-arch.h"
#include "lm-hparams.h"
#include "lm-mmap.h"

#include "anet-cpp.h"

#include <cstddef>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>

// lists of buffer types used for each layer
using buft_list_t = std::vector<std::pair<anet_backend_dev_t, anet_backend_buffer_type_t>>;

enum lm_fver {
    GGUF_FILE_VERSION_V1 = 1,
    GGUF_FILE_VERSION_V2 = 2,
    GGUF_FILE_VERSION_V3 = 3,
};

const char * lm_file_version_name(lm_fver version);

// one file of a model: open, or for a load without allocations its header and size alone
struct lm_model_part {
    FILE *       file        = nullptr;
    const void * header      = nullptr;
    size_t       header_size = 0;
    size_t       file_size   = 0;

    struct gguf_context * init_gguf(struct gguf_init_params params) const;
    std::unique_ptr<lm_file> open() const;
};

struct lm_model_loader {
    // Holds information on a model weight
    struct lm_tensor_weight {
        uint16_t  idx; // source file index
        size_t   offs; // tensor data offset in the original file

        anet_tensor * tensor;

        lm_tensor_weight(const lm_file * file, uint16_t idx, const struct gguf_context * gguf_ctx, anet_tensor * tensor) : idx(idx), tensor(tensor) {
            const int tensor_idx = gguf_find_tensor(gguf_ctx,  anet_get_name(tensor));
            if (tensor_idx < 0) {
                throw std::runtime_error(format("tensor '%s' not found in the model", anet_get_name(tensor)));
            }

            offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
            if (offs + anet_nbytes(tensor) < offs || offs + anet_nbytes(tensor) > file->size()) {
                throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", anet_get_name(tensor)));
            }
        }
    };

    // custom comparator to sort weights more nicely by layer
    struct weight_name_comparer {
        bool operator()(const std::string & a, const std::string & b) const {
            int a_layer = -1;
            int b_layer = -1;
            sscanf(a.c_str(), "blk.%d.", &a_layer);
            sscanf(b.c_str(), "blk.%d.", &b_layer);
            if (a_layer != b_layer) {
                return a_layer < b_layer;
            }
            return a < b;
        }
    };

    static const int TENSOR_NOT_REQUIRED    = 1 << 0;
    static const int TENSOR_DUPLICATED      = 1 << 1;
    static const int TENSOR_SKIP            = 1 << 2;
    static const int TENSOR_SKIP_IF_VIRTUAL = 1 << 3;
    static const int TENSOR_ALLOW_RESHAPE   = 1 << 4;
    static const int TENSOR_READ_LAZY       = 1 << 5; // read rows on demand instead of loading whole tensor; requires mmap for now
    static const int TENSOR_NO_SCALE        = 1 << 6; // this weight takes no dequantization scale

    int n_kv      = 0;
    int n_tensors = 0;
    int n_created = 0;

    uint64_t n_elements = 0;
    size_t   n_bytes    = 0;

    bool use_mmap = false;
    bool use_direct_io = false;
    bool check_tensors;
    bool no_alloc;
    bool load_mtp;

    // handle TENSOR_READ_LAZY
    // use case: keep PLE / engrams embd tensors on disk, read them on demand
    struct lazy_read {
        // set by the caller before the create_tensor() calls
        enum lm_lazy_mode mode = LM_LAZY_MODE_OFF;

        // decide whether this tensor is read lazily
        // pass w to also record it, or nullptr to only ask
        bool add(const std::string & name, const anet_tensor * t, const lm_tensor_weight * w);

        bool any() const {
            return !ranges.empty();
        }

        bool has(const anet_tensor * t) const {
            return tensors.count(anet_get_name(t)) > 0;
        }

        const lm_mmap::ranges & for_file(uint32_t idx) const {
            static const lm_mmap::ranges none;

            const auto it = ranges.find(idx);
            return it == ranges.end() ? none : it->second;
        }

        size_t n_bytes() const {
            size_t res = 0;
            for (const auto & it : ranges) {
                for (const auto & range : it.second) {
                    res += range.second - range.first;
                }
            }
            return res;
        }

        // lazy tensors are gathered on the host, so no offload setting applies to them
        static anet_backend_buffer_type_t buft();

    private:
        std::map<uint32_t, lm_mmap::ranges> ranges;
        std::set<std::string>                  tensors;
    } lazy;

    lm_files files;
    lm_ftype ftype;
    lm_fver  fver;

    lm_mmaps mappings;

    std::map<std::string, lm_tensor_weight, weight_name_comparer> weights_map;
    std::unordered_map<std::string, lm_model_kv_override> kv_overrides;
    const lm_model_tensor_buft_override * tensor_buft_overrides;

    gguf_context_ptr metadata_ptr;
    struct gguf_context * metadata; // either metadata_ptr.get() or externally set
    lm_model_set_tensor_data_t set_tensor_data;
    void * set_tensor_data_ud;
    std::vector<anet_context_ptr> contexts;

    std::string arch_name;
    LLM_KV      llm_kv    = LLM_KV(LLM_ARCH_UNKNOWN);

    size_t size_done = 0;
    size_t size_data = 0;
    std::vector<std::pair<size_t, size_t>> mmaps_used;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct anet_backend_buft_comparator {
        bool operator()(const anet_backend_buffer_type_t & lhs, const anet_backend_buffer_type_t & rhs) const {
            return strcmp(anet_backend_buft_name(lhs), anet_backend_buft_name(rhs)) < 0;
        }
    };

    // lazy tensors need dedicated context
    struct ctx_key {
        anet_backend_buffer_type_t buft;
        bool lazy;
    };

    struct ctx_key_comparator {
        bool operator()(const ctx_key & lhs, const ctx_key & rhs) const {
            if (lhs.lazy != rhs.lazy) {
                return lhs.lazy < rhs.lazy;
            }
            return strcmp(anet_backend_buft_name(lhs.buft), anet_backend_buft_name(rhs.buft)) < 0;
        }
    };

    std::map<ctx_key, anet_context_ptr, ctx_key_comparator> ctx_map;

    // buffer types of the matmul weights, their scales are placed with them
    std::unordered_map<std::string, anet_backend_buffer_type_t> matmul_weight_bufts;

    // track tensors that had to be moved for debugging:
    size_t n_tensors_moved = 0;
    std::string first_tensor_moved_name;
    std::string first_tensor_moved_type_name;
    anet_backend_buffer_type_t first_moved_from_buft = nullptr;
    anet_backend_buffer_type_t first_moved_to_buft = nullptr;

    lm_model_loader(
        struct gguf_context * metadata,
        lm_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits, // optional, only need if the split does not follow naming scheme
        const std::vector<lm_model_part> & file_parts, // the model's files in order: one, or every split part
        lm_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const lm_model_kv_override * param_overrides_p,
        const lm_model_tensor_buft_override * param_tensor_buft_overrides_p);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(const std::string & key, T & result, bool required = true);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_arr(const std::string & key, std::vector<T> & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required = true);

    template<typename T>
    bool get_arr(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_key(const std::string & key, T & result, bool required = true);

    template<typename T>
    bool get_key(enum llm_kv kid, T & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required = true);

    template<typename T>
    bool get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required = true);

    bool get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required = true);

    std::string get_arch_name() const;

    enum llm_arch get_arch() const;

    const lm_tensor_weight * get_weight(const char * name) const;

    const lm_tensor_weight & require_weight(const char * name) const;

    struct anet_tensor * get_tensor_meta(const char * name) const;

    struct anet_tensor * require_tensor_meta(const std::string & name) const;

    const struct anet_tensor * check_tensor_dims(
            const std::string & name,
            const std::vector<int64_t> & ne,
            bool required,
            bool allow_reshape) const;

    struct anet_tensor * create_tensor(
        const lm_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    void done_getting_tensors(bool partial = false) const;

    void init_mappings(bool prefetch = true, lm_mlocks * mlock_mmaps = nullptr);

    // byte range within a mapped file
    struct mapping_range {
        size_t first; // inclusive
        size_t last;  // exclusive
    };

    // sorted, non-overlapping ranges of file 'idx' that back the tensors of 'ctx'
    // ranges owned by other contexts are excluded, so that a buffer wrapping them won't pin
    // data that this context never reads (lazy tensors, -cmoe tensors, ...)
    std::vector<mapping_range> get_mapping_ranges(uint32_t idx, anet_context * ctx) const;

    // release a weight's mmap pages
    void unmap_weight(const lm_tensor_weight & w) const;

    // read a byte range of a weight's data
    // with mmap, returns a pointer into the mapping, otherwise reads into buf and returns buf
    const void * load_data_range(const lm_tensor_weight & w, size_t offs, size_t size, void * buf) const;

    // Returns false if cancelled by progress_callback
    bool load_all_data(
            struct anet_context * ctx,
            std::vector<anet_backend_buffer_t> & bufs,
            lm_mlocks * lmlocks,
            lm_progress_callback progress_callback,
            void * progress_callback_user_data);

    std::string ftype_name() const;

    void print_info() const;
};
