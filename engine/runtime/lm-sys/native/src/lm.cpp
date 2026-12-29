#include "lm.h"

#include "lm-impl.h"
#include "lm-version.h"

#include "lm-chat.h"
#include "lm-context.h"
#include "lm-mmap.h"
#include "lm-vocab.h"
#include "lm-model-loader.h"
#include "lm-model-saver.h"
#include "lm-model.h"

#include "anet.h"
#include "anet-cpp.h"
#include "anet-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cassert>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

//
// interface implementation
//

const char * lm_flash_attn_type_name(enum lm_flash_attn_type flash_attn_type) {
    switch (flash_attn_type) {
        case LM_FLASH_ATTN_TYPE_AUTO:
            return "auto";
        case LM_FLASH_ATTN_TYPE_DISABLED:
            return "disabled";
        case LM_FLASH_ATTN_TYPE_ENABLED:
            return "enabled";
    }
    ANET_ABORT("fatal error");
}

const char * lm_load_mode_name(enum lm_load_mode load_mode) {
    switch (load_mode) {
        case LM_LOAD_MODE_AUTO:
            return "auto";
        case LM_LOAD_MODE_NONE:
            return "none";
        case LM_LOAD_MODE_MMAP:
            return "mmap";
        case LM_LOAD_MODE_MLOCK:
            return "mlock";
        case LM_LOAD_MODE_MMAP_MLOCK:
            return "mmap+mlock";
        case LM_LOAD_MODE_DIRECT_IO:
            return "dio";
    }
    ANET_ABORT("fatal error");
}

enum lm_load_mode lm_load_mode_from_str(const char * str) {
    if (std::strcmp(str, "auto")       == 0) { return LM_LOAD_MODE_AUTO;       }
    if (std::strcmp(str, "none")       == 0) { return LM_LOAD_MODE_NONE;       }
    if (std::strcmp(str, "mmap")       == 0) { return LM_LOAD_MODE_MMAP;       }
    if (std::strcmp(str, "mlock")      == 0) { return LM_LOAD_MODE_MLOCK;      }
    if (std::strcmp(str, "mmap+mlock") == 0) { return LM_LOAD_MODE_MMAP_MLOCK; }
    if (std::strcmp(str, "dio")        == 0) { return LM_LOAD_MODE_DIRECT_IO;  }
    ANET_ABORT("unknown load mode: %s", str);
}

struct lm_sampler_chain_params lm_sampler_chain_default_params() {
    struct lm_sampler_chain_params result = {
        /*.no_perf =*/ true,
    };

    return result;
}

size_t lm_max_devices(void) {
    return 16;
}

size_t lm_max_tensor_buft_overrides() {
    return 4096;
}

bool lm_supports_mmap(void) {
    return lm_mmap::SUPPORTED;
}

bool lm_supports_mlock(void) {
    return lm_mlock::SUPPORTED;
}

bool lm_supports_gpu_offload(void) {
    if (!anet_backend_reg_count()) {
        anet_backend_load_all();
    }
    return anet_backend_dev_by_type(ANET_BACKEND_DEVICE_TYPE_GPU) != nullptr ||
           anet_backend_dev_by_type(ANET_BACKEND_DEVICE_TYPE_IGPU) != nullptr ||
           lm_supports_rpc();
}

bool lm_supports_rpc(void) {
    if (!anet_backend_reg_count()) {
        anet_backend_load_all();
    }
    return anet_backend_reg_by_name("RPC") != nullptr;
}

const char * lm_version(void) {
    return LM_VERSION;
}

void lm_backend_init(void) {
    anet_time_init();

    // needed to initialize f16 tables
    {
        struct anet_init_params params = { 0, NULL, false };
        struct anet_context * ctx = anet_init(params);
        anet_free(ctx);
    }

    if (!anet_backend_reg_count()) {
        anet_backend_load_all();
    }
}

void lm_numa_init(enum anet_numa_strategy numa) {
    if (numa != ANET_NUMA_STRATEGY_DISABLED) {
        auto * dev = anet_backend_dev_by_type(ANET_BACKEND_DEVICE_TYPE_CPU);
        ANET_ASSERT(dev && "CPU backend is not loaded");
        auto * reg = anet_backend_dev_backend_reg(dev);
        auto * numa_init_fn = (decltype(anet_numa_init) *) anet_backend_reg_get_proc_address(reg, "anet_backend_cpu_numa_init");
        if (numa_init_fn) {
            numa_init_fn(numa);
        }
    }
}

void lm_backend_free(void) {
    anet_quantize_free();
}

int64_t lm_time_us(void) {
    return anet_time_us();
}

// returns true on success
static bool lm_prepare_model_devices(const lm_model_params & params, lm_model * model) {
    // create list of devices to use with this model
    if (params.devices) {
        if (params.split_mode == LM_SPLIT_MODE_TENSOR) {
            size_t n_devs = 0;
            while (params.devices[n_devs]) {
                n_devs++;
            }
            if (n_devs == 0) {
                LM_LOG_ERROR("%s: LM_SPLIT_MODE_TENSOR needs >= 1 devices\n", __func__);
                return false;
            }
            LM_LOG_INFO("%s: creating a Meta device with %zu devices\n", __func__, n_devs);
            for (size_t i = 0; i < n_devs; ++i) {
                LM_LOG_INFO("%s: - device %zu: %s\n", __func__, i, anet_backend_dev_name(params.devices[i]));
            }
            model->get_split_state_ud.n_devices = n_devs;
            model->get_split_state_ud.model = model;
            model->devices.push_back({
                true, anet_backend_meta_device(
                params.devices, n_devs, lm_meta_device_get_split_state, &model->get_split_state_ud)
            });
        } else {
            for (anet_backend_dev_t * dev = params.devices; *dev; ++dev) {
                model->devices.push_back({false, *dev});
            }
        }
    } else {
        // default device selection

        // build list of available devices
        std::vector<lm_device> gpus;
        std::vector<lm_device> igpus;
        std::vector<lm_device> rpc_servers;

        if (params.split_mode == LM_SPLIT_MODE_TENSOR) {
            std::vector<anet_backend_dev_t> devs;
            devs.reserve(anet_backend_dev_count());
            for (size_t i = 0; i < anet_backend_dev_count(); ++i) {
                auto * dev = anet_backend_dev_get(i);
                if (anet_backend_dev_buffer_type(dev) == anet_backend_cpu_buffer_type()) {
                    LM_LOG_INFO("%s: skipping %s (%s) for tensor parallelism\n", __func__, anet_backend_dev_name(dev), anet_backend_dev_description(dev));
                    continue;
                }
                devs.push_back(dev);
            }
            if (devs.empty()) {
                LM_LOG_ERROR("%s: LM_SPLIT_MODE_TENSOR needs >= 1 devices\n", __func__);
                return false;
            }

            LM_LOG_INFO("%s: creating a Meta device for tensor parallelism from %zu devices:\n", __func__, devs.size());
            for (size_t i = 0; i < devs.size(); ++i) {
                LM_LOG_INFO("%s: - device %zu: %s (%s)\n", __func__, i, anet_backend_dev_name(devs[i]), anet_backend_dev_description(devs[i]));
            }

            ANET_ASSERT(!devs.empty());
            model->get_split_state_ud.n_devices = devs.size();
            model->get_split_state_ud.model     = model;
            gpus.push_back({
                true, anet_backend_meta_device(
                devs.data(), devs.size(), lm_meta_device_get_split_state, &model->get_split_state_ud)
            });
        } else {
            for (size_t i = 0; i < anet_backend_dev_count(); ++i) {
                anet_backend_dev_t dev = anet_backend_dev_get(i);
                switch (anet_backend_dev_type(dev)) {
                    case ANET_BACKEND_DEVICE_TYPE_CPU:
                    case ANET_BACKEND_DEVICE_TYPE_ACCEL:
                        // skip CPU backends since they are handled separately
                        break;

                    case ANET_BACKEND_DEVICE_TYPE_GPU: {
                        anet_backend_reg_t reg = anet_backend_dev_backend_reg(dev);
                        if (anet_backend_reg_name(reg) == std::string("RPC")) {
                            rpc_servers.push_back({false, dev});
                        } else {
                            // check if there is already a GPU with the same device id
                            anet_backend_dev_props props;
                            anet_backend_dev_get_props(dev, &props);
                            auto it = std::find_if(gpus.begin(), gpus.end(), [&props](const lm_device & d) {
                                anet_backend_dev_props d_props;
                                anet_backend_dev_get_props(d.dev, &d_props);
                                if (props.device_id && d_props.device_id) {
                                    return strcmp(props.device_id, d_props.device_id) == 0;
                                }
                                return false;
                            });

                            if (it != gpus.end()) {
                                LM_LOG_INFO("%s: skipping device %s (%s) with id %s - already using device %s (%s) with the same id\n",
                                        __func__,
                                        anet_backend_dev_name(dev), anet_backend_dev_description(dev),
                                        props.device_id ? props.device_id : "unknown id",
                                        anet_backend_dev_name(it->dev), anet_backend_dev_description(it->dev));
                            } else {
                                gpus.push_back({false, dev});
                            }
                        }
                        break;
                    }

                    case ANET_BACKEND_DEVICE_TYPE_IGPU:
                        // igpus.empty() - workaround for integrated devices seen by multiple backends
                        // anet_backend_dev_backend_reg - allow devices of the same backend regardless if integrated
                        if (igpus.empty() || anet_backend_dev_backend_reg(dev) == anet_backend_dev_backend_reg(igpus.back().dev)) {
                            igpus.push_back({false, dev});
                        }
                        break;
                    case ANET_BACKEND_DEVICE_TYPE_META:
                        ANET_ABORT("fatal error");
                }
            }
        }

        // add RPC servers at the front of the list to minimize network transfers
        model->devices.insert(model->devices.begin(), rpc_servers.begin(), rpc_servers.end());

        // add GPUs
        model->devices.insert(model->devices.end(), gpus.begin(), gpus.end());

        // add integrated GPUs only if no discrete GPUs were found
        // (RPC servers do not count, otherwise the local iGPU would be dropped on iGPU+RPC setups)
        if (gpus.empty()) {
            model->devices.insert(model->devices.end(), igpus.begin(), igpus.end());
        }
    }

    // if using single GPU mode, remove all except the main GPU
    if (params.split_mode == LM_SPLIT_MODE_NONE && !model->devices.empty()) {
        if (params.main_gpu < 0) {
            model->devices.clear();
        } else {
            if (params.main_gpu >= (int)model->devices.size()) {
                LM_LOG_ERROR("%s: invalid value for main_gpu: %d (available devices: %zu)\n", __func__, params.main_gpu, model->devices.size());
                return false;
            }
            lm_device main_gpu = model->devices[params.main_gpu];
            model->devices.clear();
            model->devices.push_back(main_gpu);
        }
    }

    for (const auto & dev : model->devices) {
        anet_backend_dev_props props;
        anet_backend_dev_get_props(dev.dev, &props);
        LM_LOG_INFO("%s: using device %s (%s) (%s) - %zu MiB free\n", __func__,
                anet_backend_dev_name(dev.dev), anet_backend_dev_description(dev.dev),
                props.device_id ? props.device_id : "unknown id",
                props.memory_free/1024/1024);
    }

    return true;
}

// Returns 0 on success, -1 on error, and -2 on cancellation via lm_progress_callback
static std::pair<int, lm_model *> lm_model_load(struct gguf_context * metadata, lm_model_set_tensor_data_t set_tensor_data, void * set_tensor_data_ud,
        const std::string & fname, std::vector<std::string> & splits, const std::vector<lm_model_part> & file_parts, lm_model_params & params) {
    try {
        lm_model_loader ml(metadata, set_tensor_data, set_tensor_data_ud, fname, splits, file_parts, params.load_mode,
            params.check_tensors, params.no_alloc, params.load_mtp, params.kv_overrides, params.tensor_buft_overrides);

        ml.lazy.mode = params.lazy_mode;

        ml.print_info();
        std::unique_ptr<lm_model> model_ptr(lm_model_create(ml, params));

        bool ok = lm_prepare_model_devices(params, model_ptr.get());
        if (!ok) {
            return {-1, nullptr};
        }

        auto * model = dynamic_cast<lm_model_base *>(model_ptr.get());
        if (model == nullptr) {
            ANET_ABORT("fatal error: model does not implement lm_model_base");
        }

        // loading time will be recalculated after the first eval, so
        // we take page faults deferred by mmap() into consideration
        model->t_load_us = 0;
        time_meas tm(model->t_load_us);

        model->t_start_us = tm.t_start_us;

        model->hparams.vocab_only = params.vocab_only;

        try {
            model->load_hparams(ml);
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model hyperparameters: " + std::string(e.what()));
        }
        if (model->arch == LLM_ARCH_CLIP) {
            throw std::runtime_error("CLIP cannot be used as main model, use it with --mmproj instead");
        }
        try {
            model->load_vocab(ml);
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model vocabulary: " + std::string(e.what()));
        }

        model->load_stats(ml);
        model->print_info();

        if (params.vocab_only) {
            LM_LOG_INFO("%s: vocab only - skipping tensors\n", __func__);
            return {0, model_ptr.release()};
        }

        if (!model->load_tensors(ml)) {
            return {-2, nullptr};
        }

        return {0, model_ptr.release()};
    } catch (const std::exception & err) {
        LM_LOG_ERROR("%s: error loading model: %s\n", __func__, err.what());
        return {-1, nullptr};
    }
}

static struct lm_model * lm_model_load_from_file_impl(
        struct gguf_context * metadata,
        lm_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & path_model,
        std::vector<std::string> & splits,
        const std::vector<lm_model_part> & file_parts,
        struct lm_model_params params) {
    {
        int n_sources_defined = 0;
        if (metadata != nullptr) {
            n_sources_defined++;
        }
        if (!path_model.empty()) {
            n_sources_defined++;
        }
        if (!file_parts.empty()) {
            n_sources_defined++;
        }
        if (n_sources_defined != 1) {
            LM_LOG_ERROR("%s: exactly one out metadata, path_model, and file must be defined\n", __func__);
            return nullptr;
        }
    }
    // TODO: remove
    anet_time_init();

    if (!params.vocab_only && anet_backend_reg_count() == 0) {
        LM_LOG_ERROR("%s: no backends are loaded. hint: use anet_backend_load() or anet_backend_load_all() to load a backend before calling this function\n", __func__);
        return nullptr;
    }

    unsigned cur_percentage = 0;
    if (params.progress_callback == NULL) {
        params.progress_callback_user_data = &cur_percentage;
        params.progress_callback = [](float progress, void * ctx) {
            unsigned * cur_percentage_p = (unsigned *) ctx;
            unsigned percentage = (unsigned) (100 * progress);
            while (percentage > *cur_percentage_p) {
                *cur_percentage_p = percentage;
                LM_LOG_CONT(".");
                if (percentage >= 100) {
                    LM_LOG_CONT("\n");
                }
            }
            return true;
        };
    }

    const auto [status, model] = lm_model_load(metadata, set_tensor_data, set_tensor_data_ud, path_model, splits, file_parts, params);
    ANET_ASSERT(status <= 0);
    if (status < 0) {
        if (status == -1) {
            LM_LOG_ERROR("%s: failed to load model\n", __func__);
        } else if (status == -2) {
            LM_LOG_INFO("%s: cancelled model load\n", __func__);
        }

        if (model) {
            lm_model_free(model);
        }
        return nullptr;
    }

    return model;
}

struct lm_model * lm_model_init_from_user(
        struct gguf_context * metadata,
        lm_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        struct lm_model_params params) {
    ANET_ASSERT(metadata != nullptr);
    std::string path_model;
    std::vector<std::string> splits = {};
    params.load_mode = LM_LOAD_MODE_NONE;
    params.use_extra_bufts = false;
    return lm_model_load_from_file_impl(metadata, set_tensor_data, set_tensor_data_ud, path_model, splits, /*file_parts*/ {}, params);
}

struct lm_model * lm_model_load_from_file(
        const char * path_model,
        struct lm_model_params params) {
    std::vector<std::string> splits = {};
    return lm_model_load_from_file_impl(nullptr, nullptr, nullptr, path_model, splits, /*file_parts*/ {}, params);
}

struct lm_model * lm_model_load_from_splits(
        const char ** paths,
        size_t n_paths,
        struct lm_model_params params) {
    std::vector<std::string> splits;
    if (n_paths == 0) {
        LM_LOG_ERROR("%s: list of splits is empty\n", __func__);
        return nullptr;
    }
    splits.reserve(n_paths);
    for (size_t i = 0; i < n_paths; ++i) {
        splits.push_back(paths[i]);
    }
    return lm_model_load_from_file_impl(nullptr, nullptr, nullptr, splits.front(), splits, /*file_parts*/ {}, params);
}

struct lm_model * lm_model_load_from_file_ptr(FILE * file, struct lm_model_params params) {
    if (!file) {
        LM_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }
    std::string path_model;
    std::vector<std::string> splits = {};
    lm_model_part part;
    part.file = file;
    const std::vector<lm_model_part> file_parts = { part };
    return lm_model_load_from_file_impl(nullptr, nullptr, nullptr, path_model, splits, file_parts, params);
}

struct lm_model * lm_model_load_from_file_ptrs(FILE ** files, size_t n_files, struct lm_model_params params) {
    if (files == nullptr || n_files == 0) {
        LM_LOG_ERROR("%s: list of files is empty\n", __func__);
        return nullptr;
    }
    std::vector<lm_model_part> file_parts(n_files);
    for (size_t i = 0; i < n_files; ++i) {
        if (files[i] == nullptr) {
            LM_LOG_ERROR("%s: file %zu of %zu is NULL\n", __func__, i + 1, n_files);
            return nullptr;
        }
        file_parts[i].file = files[i];
    }
    std::string path_model;
    std::vector<std::string> splits = {};
    return lm_model_load_from_file_impl(nullptr, nullptr, nullptr, path_model, splits, file_parts, params);
}

struct lm_model * lm_model_load_from_headers(const struct lm_model_header * headers, size_t n_headers, struct lm_model_params params) {
    if (headers == nullptr || n_headers == 0) {
        LM_LOG_ERROR("%s: list of headers is empty\n", __func__);
        return nullptr;
    }
    if (!params.no_alloc) {
        LM_LOG_ERROR("%s: a header holds no weights, so it loads only without allocations\n", __func__);
        return nullptr;
    }
    // neither maps a file nor reads from it
    params.load_mode = LM_LOAD_MODE_NONE;
    params.lazy_mode = LM_LAZY_MODE_OFF;

    std::vector<lm_model_part> file_parts(n_headers);
    for (size_t i = 0; i < n_headers; ++i) {
        if (headers[i].data == nullptr || headers[i].size > headers[i].file_size || headers[i].file_size > SIZE_MAX) {
            LM_LOG_ERROR("%s: header %zu of %zu is missing or larger than its file\n", __func__, i + 1, n_headers);
            return nullptr;
        }
        file_parts[i].header      = headers[i].data;
        file_parts[i].header_size = headers[i].size;
        file_parts[i].file_size   = (size_t) headers[i].file_size;
    }
    std::string path_model;
    std::vector<std::string> splits = {};
    return lm_model_load_from_file_impl(nullptr, nullptr, nullptr, path_model, splits, file_parts, params);
}

void lm_model_save_to_file(const struct lm_model * model, const char * path_model) {
    lm_model_saver ms(model);
    ms.add_kv_from_model();
    ms.add_tensors_from_model();
    ms.save(path_model);
}

//
// chat templates
//

int32_t lm_chat_apply_template(
                              const char * tmpl,
         const struct lm_chat_message * chat,
                                  size_t   n_msg,
                                    bool   add_ass,
                                    char * buf,
                                 int32_t   length) {
    const std::string curr_tmpl(tmpl == nullptr ? "chatml" : tmpl);

    // format the chat to string
    std::vector<const lm_chat_message *> chat_vec;
    chat_vec.resize(n_msg);
    for (size_t i = 0; i < n_msg; i++) {
        chat_vec[i] = &chat[i];
    }

    std::string formatted_chat;
    llm_chat_template detected_tmpl = llm_chat_detect_template(curr_tmpl);
    if (detected_tmpl == LLM_CHAT_TEMPLATE_UNKNOWN) {
        return -1;
    }
    int32_t res = llm_chat_apply_template(detected_tmpl, chat_vec, formatted_chat, add_ass);
    if (res < 0) {
        return res;
    }
    if (buf && length > 0) {
        strncpy(buf, formatted_chat.c_str(), length);
    }
    return res;
}

//
// model split
//

int32_t lm_split_path(
    char * split_path,
    size_t maxlen,
    const char * path_prefix,
    int32_t split_no,
    int32_t split_count) {

    static const char * const SPLIT_PATH_FORMAT = "%s-%05d-of-%05d.gguf";

    const int written = snprintf(
        split_path,
        maxlen,
        SPLIT_PATH_FORMAT,
        path_prefix,
        split_no + 1,
        split_count
    );

    if (written < 0 || (size_t) written >= maxlen) {
        return 0;
    }

    return (int32_t) written;
}

int32_t lm_split_prefix(
    char * split_prefix,
    size_t maxlen,
    const char * split_path,
    int32_t split_no,
    int32_t split_count) {

    const std::string str_split_path(split_path);

    char postfix[32];
    snprintf(postfix, sizeof(postfix), "-%05d-of-%05d.gguf", split_no + 1, split_count);

    const std::string str_postfix(postfix);
    if (str_split_path.size() <= str_postfix.size()) {
        return 0;
    }

    const size_t size_prefix = str_split_path.size() - str_postfix.size();

    if (str_split_path.compare(size_prefix, std::string::npos, str_postfix) == 0) {
        const size_t copy_len = std::min(size_prefix + 1, maxlen);
        snprintf(split_prefix, copy_len, "%s", split_path);

        return (int32_t) size_prefix;
    }

    return 0;
}

const char * lm_print_system_info(void) {
    static std::string s;
    s.clear(); // Clear the string, since it's static, otherwise it will accumulate data from previous calls.

    for (size_t i = 0; i < anet_backend_reg_count(); i++) {
        auto * reg = anet_backend_reg_get(i);
        auto * get_features_fn = (anet_backend_get_features_t) anet_backend_reg_get_proc_address(reg, "anet_backend_get_features");
        if (get_features_fn) {
            anet_backend_feature * features = get_features_fn(reg);
            s += anet_backend_reg_name(reg);
            s += " : ";
            for (; features->name; features++) {
                s += features->name;
                s += " = ";
                s += features->value;
                s += " | ";
            }
        }
    }

    return s.c_str();
}

