#include "anet-backend-impl.h"
#include "anet-backend.h"
#include "anet-backend-dl.h"
#include "anet-impl.h"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include <cctype>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#elif defined(__APPLE__)
#    include <mach-o/dyld.h>
#    include <dlfcn.h>
#else
#    include <dlfcn.h>
#    include <unistd.h>
#endif

// Backend registry
#ifdef ANET_USE_CPU
#include "anet-cpu.h"
#endif

#ifdef ANET_USE_CUDA
#include "anet-cuda.h"
#endif

#ifdef ANET_USE_METAL
#include "anet-metal.h"
#endif

#ifdef ANET_USE_HRX
#include "anet-hrx.h"
#endif // ANET_USE_HRX

#ifdef ANET_USE_SYCL
#include "anet-sycl.h"
#endif

#ifdef ANET_USE_VULKAN
#include "anet-vulkan.h"
#endif

#ifdef ANET_USE_WEBGPU
#include "anet-webgpu.h"
#endif

#ifdef ANET_USE_ZDNN
#include "anet-zdnn.h"
#endif

#ifdef ANET_USE_OPENCL
#include "anet-opencl.h"
#endif

#ifdef ANET_USE_HEXAGON
#include "anet-hexagon.h"
#endif

#ifdef ANET_USE_BLAS
#include "anet-blas.h"
#endif

#ifdef ANET_USE_RPC
#include "anet-rpc.h"
#endif

#ifdef ANET_USE_VIRTGPU_FRONTEND
#include "anet-virtgpu.h"
#endif

#ifdef ANET_USE_CANN
#include "anet-cann.h"
#endif

#ifdef ANET_USE_ZENDNN
#include "anet-zendnn.h"
#endif

#ifdef ANET_USE_OPENVINO
#include "anet-openvino.h"
#endif

#ifdef ANET_USE_ET
#include "anet-et.h"
#endif

namespace fs = std::filesystem;

static std::string path_str(const fs::path & path) {
    try {
#if defined(__cpp_lib_char8_t)
        // C++20 and later: u8string() returns std::u8string
        const std::u8string u8str = path.u8string();
        return std::string(reinterpret_cast<const char *>(u8str.data()), u8str.size());
#else
        // C++17: u8string() returns std::string
        return path.u8string();
#endif
    } catch (...) {
        return std::string();
    }
}

struct anet_backend_reg_entry {
    anet_backend_reg_t reg;
    dl_handle_ptr handle;
};

struct anet_backend_registry {
    std::vector<anet_backend_reg_entry> backends;
    std::vector<anet_backend_dev_t> devices;

    anet_backend_registry() {
        // a process that only asks about the processor does not start the driver of a card, which takes seconds on some machines
        [[maybe_unused]] const bool processor_only = getenv("ANET_PROCESSOR_ONLY") != nullptr;
#ifdef ANET_USE_CUDA
        if (!processor_only) {
            register_backend(anet_backend_cuda_reg());
        }
#endif
#ifdef ANET_USE_METAL
        if (!processor_only) {
            register_backend(anet_backend_metal_reg());
        }
#endif
#ifdef ANET_USE_HRX
        register_backend(anet_backend_hrx_reg());
#endif // ANET_USE_HRX
#ifdef ANET_USE_SYCL
        register_backend(anet_backend_sycl_reg());
#endif
#ifdef ANET_USE_VULKAN
    // Add runtime disable check
    if (getenv("ANET_DISABLE_VULKAN") == nullptr && !processor_only) {
        register_backend(anet_backend_vk_reg());
    } else {
        ANET_LOG_DEBUG("Vulkan backend disabled by ANET_DISABLE_VULKAN environment variable\n");
    }
#endif
#ifdef ANET_USE_WEBGPU
        register_backend(anet_backend_webgpu_reg());
#endif
#ifdef ANET_USE_ZDNN
        register_backend(anet_backend_zdnn_reg());
#endif
#ifdef ANET_USE_VIRTGPU_FRONTEND
        register_backend(anet_backend_virtgpu_reg());
#endif

#ifdef ANET_USE_OPENCL
        register_backend(anet_backend_opencl_reg());
#endif
#ifdef ANET_USE_ZENDNN
        register_backend(anet_backend_zendnn_reg());
#endif
#ifdef ANET_USE_HEXAGON
        register_backend(anet_backend_hexagon_reg());
#endif
#ifdef ANET_USE_CANN
        register_backend(anet_backend_cann_reg());
#endif
#ifdef ANET_USE_BLAS
        register_backend(anet_backend_blas_reg());
#endif
#ifdef ANET_USE_RPC
        register_backend(anet_backend_rpc_reg());
#endif
#ifdef ANET_USE_OPENVINO
        register_backend(anet_backend_openvino_reg());
#endif
#ifdef ANET_USE_ET
        register_backend(anet_backend_et_reg());
#endif
#ifdef ANET_USE_CPU
        register_backend(anet_backend_cpu_reg());
#endif
    }

    ~anet_backend_registry() {
        // FIXME: backends cannot be safely unloaded without a function to destroy all the backend resources,
        // since backend threads may still be running and accessing resources from the dynamic library
        for (auto & entry : backends) {
            if (entry.handle) {
                entry.handle.release(); // NOLINT
            }
        }
    }

    void register_backend(anet_backend_reg_t reg, dl_handle_ptr handle = nullptr) {
        if (!reg) {
            return;
        }

        for (auto & entry : backends) {
            if (entry.reg == reg) {
                return;
            }
        }

#ifndef NDEBUG
        ANET_LOG_DEBUG("%s: registered backend %s (%zu devices)\n",
            __func__, anet_backend_reg_name(reg), anet_backend_reg_dev_count(reg));
#endif
        backends.push_back({ reg, std::move(handle) });
        for (size_t i = 0; i < anet_backend_reg_dev_count(reg); i++) {
            register_device(anet_backend_reg_dev_get(reg, i));
        }
    }

    void register_device(anet_backend_dev_t device) {
        for (auto & dev : devices) {
            if (dev == device) {
                return;
            }
        }

#ifndef NDEBUG
        ANET_LOG_DEBUG("%s: registered device %s (%s)\n", __func__, anet_backend_dev_name(device), anet_backend_dev_description(device));
#endif
        devices.push_back(device);
    }

    anet_backend_reg_t load_backend(const fs::path & path, bool silent) {
        dl_handle_ptr handle { dl_load_library(path) };
        if (!handle) {
            if (!silent) {
                ANET_LOG_ERROR("%s: failed to load %s: %s\n", __func__, path_str(path).c_str(), dl_error());
            }
            return nullptr;
        }

        auto score_fn = (anet_backend_score_t) dl_get_sym(handle.get(), "anet_backend_score");
        if (score_fn && score_fn() == 0) {
            if (!silent) {
                ANET_LOG_INFO("%s: backend %s is not supported on this system\n", __func__, path_str(path).c_str());
            }
            return nullptr;
        }

        auto backend_init_fn = (anet_backend_init_t) dl_get_sym(handle.get(), "anet_backend_init");
        if (!backend_init_fn) {
            if (!silent) {
                ANET_LOG_ERROR("%s: failed to find anet_backend_init in %s\n", __func__, path_str(path).c_str());
            }
            return nullptr;
        }

        anet_backend_reg_t reg = backend_init_fn();
        if (!reg || reg->api_version != ANET_BACKEND_API_VERSION) {
            if (!silent) {
                if (!reg) {
                    ANET_LOG_ERROR("%s: failed to initialize backend from %s: anet_backend_init returned NULL\n",
                        __func__, path_str(path).c_str());
                } else {
                    ANET_LOG_ERROR("%s: failed to initialize backend from %s: incompatible API version (backend: %d, current: %d)\n",
                        __func__, path_str(path).c_str(), reg->api_version, ANET_BACKEND_API_VERSION);
                }
            }
            return nullptr;
        }

        ANET_LOG_INFO("%s: loaded %s backend from %s\n", __func__, anet_backend_reg_name(reg), path_str(path).c_str());

        register_backend(reg, std::move(handle));

        return reg;
    }

    void unload_backend(anet_backend_reg_t reg, bool silent) {
        auto it = std::find_if(backends.begin(), backends.end(),
                               [reg](const anet_backend_reg_entry & entry) { return entry.reg == reg; });

        if (it == backends.end()) {
            if (!silent) {
                ANET_LOG_ERROR("%s: backend not found\n", __func__);
            }
            return;
        }

        if (!silent) {
            ANET_LOG_DEBUG("%s: unloading %s backend\n", __func__, anet_backend_reg_name(reg));
        }

        // remove devices
        devices.erase(
            std::remove_if(devices.begin(), devices.end(),
                            [reg](anet_backend_dev_t dev) { return anet_backend_dev_backend_reg(dev) == reg; }),
            devices.end());

        // remove backend
        backends.erase(it);
    }
};

static anet_backend_registry & get_reg() {
    static anet_backend_registry reg;
    return reg;
}

// Internal API
void anet_backend_register(anet_backend_reg_t reg) {
    get_reg().register_backend(reg);
}

void anet_backend_device_register(anet_backend_dev_t device) {
    get_reg().register_device(device);
}

// Backend (reg) enumeration
static bool striequals(const char * a, const char * b) {
    for (; *a && *b; a++, b++) {
        if (std::tolower(*a) != std::tolower(*b)) {
            return false;
        }
    }
    return *a == *b;
}

size_t anet_backend_reg_count() {
    return get_reg().backends.size();
}

anet_backend_reg_t anet_backend_reg_get(size_t index) {
    ANET_ASSERT(index < anet_backend_reg_count());
    return get_reg().backends[index].reg;
}

anet_backend_reg_t anet_backend_reg_by_name(const char * name) {
    for (size_t i = 0; i < anet_backend_reg_count(); i++) {
        anet_backend_reg_t reg = anet_backend_reg_get(i);
        if (striequals(anet_backend_reg_name(reg), name)) {
            return reg;
        }
    }
    return nullptr;
}

// Device enumeration
size_t anet_backend_dev_count() {
    return get_reg().devices.size();
}

anet_backend_dev_t anet_backend_dev_get(size_t index) {
    ANET_ASSERT(index < anet_backend_dev_count());
    return get_reg().devices[index];
}

anet_backend_dev_t anet_backend_dev_by_name(const char * name) {
    for (size_t i = 0; i < anet_backend_dev_count(); i++) {
        anet_backend_dev_t dev = anet_backend_dev_get(i);
        if (striequals(anet_backend_dev_name(dev), name)) {
            return dev;
        }
    }
    return nullptr;
}

anet_backend_dev_t anet_backend_dev_by_type(enum anet_backend_dev_type type) {
    for (size_t i = 0; i < anet_backend_dev_count(); i++) {
        anet_backend_dev_t dev = anet_backend_dev_get(i);
        if (anet_backend_dev_type(dev) == type) {
            return dev;
        }
    }
    return nullptr;
}

// Convenience functions
anet_backend_t anet_backend_init_by_name(const char * name, const char * params) {
    anet_backend_dev_t dev = anet_backend_dev_by_name(name);
    if (!dev) {
        return nullptr;
    }
    return anet_backend_dev_init(dev, params);
}

anet_backend_t anet_backend_init_by_type(enum anet_backend_dev_type type, const char * params) {
    anet_backend_dev_t dev = anet_backend_dev_by_type(type);
    if (!dev) {
        return nullptr;
    }
    return anet_backend_dev_init(dev, params);
}

anet_backend_t anet_backend_init_best(void) {
    anet_backend_dev_t dev = anet_backend_dev_by_type(ANET_BACKEND_DEVICE_TYPE_GPU);
    dev = dev ? dev : anet_backend_dev_by_type(ANET_BACKEND_DEVICE_TYPE_IGPU);
    dev = dev ? dev : anet_backend_dev_by_type(ANET_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) {
        return nullptr;
    }
    return anet_backend_dev_init(dev, nullptr);
}

// Dynamic loading
anet_backend_reg_t anet_backend_load(const char * path) {
    return get_reg().load_backend(path, false);
}

void anet_backend_unload(anet_backend_reg_t reg) {
    get_reg().unload_backend(reg, true);
}

static fs::path get_executable_path() {
#if defined(__APPLE__)
    // get executable path
    std::vector<char> path;
    uint32_t size;
    while (true) {
        size = path.size();
        if (_NSGetExecutablePath(path.data(), &size) == 0) {
            break;
        }
        path.resize(size);
    }
    std::string base_path(path.data(), size);
    // remove executable name
    auto last_slash = base_path.find_last_of('/');
    if (last_slash != std::string::npos) {
        base_path = base_path.substr(0, last_slash);
    }
    return base_path + "/";
#elif defined(__linux__) || defined(__FreeBSD__)
    std::string base_path = ".";
    std::vector<char> path(1024);
    while (true) {
        // get executable path
#    if defined(__linux__)
        ssize_t len = readlink("/proc/self/exe", path.data(), path.size());
#    elif defined(__FreeBSD__)
        ssize_t len = readlink("/proc/curproc/file", path.data(), path.size());
#    endif
        if (len == -1) {
            break;
        }
        if (len < (ssize_t) path.size()) {
            base_path = std::string(path.data(), len);
            // remove executable name
            auto last_slash = base_path.find_last_of('/');
            if (last_slash != std::string::npos) {
                base_path = base_path.substr(0, last_slash);
            }
            break;
        }
        path.resize(path.size() * 2);
    }

    return base_path + "/";
#elif defined(_WIN32)
    std::vector<wchar_t> path(MAX_PATH);
    DWORD len = GetModuleFileNameW(NULL, path.data(), path.size());
    if (len == 0) {
        return {};
    }
    std::wstring base_path(path.data(), len);
    // remove executable name
    auto last_slash = base_path.find_last_of('\\');
    if (last_slash != std::string::npos) {
        base_path = base_path.substr(0, last_slash);
    }
    return base_path + L"\\";
#else
    return {};
#endif
}

static fs::path backend_filename_prefix() {
#ifdef _WIN32
    return fs::u8path("anet-");
#else
    return fs::u8path("libanet-");
#endif
}

static fs::path backend_filename_extension() {
#ifdef _WIN32
    return fs::u8path(".dll");
#else
    return fs::u8path(".so");
#endif
}

static anet_backend_reg_t anet_backend_load_best(const char * name, bool silent, const char * user_search_path) {
    // enumerate all the files that match [lib]anet-name-*.[so|dll] in the search paths
    const fs::path name_path = fs::u8path(name);
    const fs::path file_prefix = backend_filename_prefix().native() + name_path.native() + fs::u8path("-").native();
    const fs::path file_extension = backend_filename_extension();

    std::vector<fs::path> search_paths;
    if (user_search_path == nullptr) {
#ifdef ANET_BACKEND_DIR
        search_paths.push_back(fs::u8path(ANET_BACKEND_DIR));
#endif
        // default search paths: executable directory, current directory
        search_paths.push_back(get_executable_path());
        std::error_code cwd_ec;
        const fs::path cwd = fs::current_path(cwd_ec);
        if (cwd_ec) {
            ANET_LOG_DEBUG("%s: failed to get current directory: %s\n", __func__, cwd_ec.message().c_str());
        } else {
            search_paths.push_back(cwd);
        }
    } else {
        search_paths.push_back(fs::u8path(user_search_path));
    }

    int best_score = 0;
    fs::path best_path;
    std::error_code ec;

    for (const auto & search_path : search_paths) {
        std::error_code dir_ec;
        fs::directory_iterator dir_it(search_path, dir_ec);

        for (const fs::directory_iterator end; dir_it != end; dir_it.increment(dir_ec)) {
            const auto & entry = *dir_it;
            if (entry.is_regular_file(ec)) {
                auto filename = entry.path().filename();
                auto ext = entry.path().extension();
                if (filename.native().find(file_prefix) == 0 && ext == file_extension) {
                    dl_handle_ptr handle { dl_load_library(entry) };
                    if (!handle && !silent) {
                        ANET_LOG_ERROR("%s: failed to load %s: %s\n", __func__, path_str(entry.path()).c_str(), dl_error());
                    }
                    if (handle) {
                        auto score_fn = (anet_backend_score_t) dl_get_sym(handle.get(), "anet_backend_score");
                        if (score_fn) {
                            int s = score_fn();
#ifndef NDEBUG
                            ANET_LOG_DEBUG("%s: %s score: %d\n", __func__, path_str(entry.path()).c_str(), s);
#endif
                            if (s > best_score) {
                                best_score = s;
                                best_path = entry.path();
                            }
                        } else {
                            if (!silent) {
                                ANET_LOG_INFO("%s: failed to find anet_backend_score in %s\n", __func__, path_str(entry.path()).c_str());
                            }
                        }
                    }
                }
            }
        }

        if (dir_ec) {
            ANET_LOG_DEBUG("%s: failed to enumerate %s: %s\n", __func__, path_str(search_path).c_str(), dir_ec.message().c_str());
        }
    }

    if (best_score == 0) {
        // try to load the base backend
        for (const auto & search_path : search_paths) {
            fs::path filename = backend_filename_prefix().native() + name_path.native() + backend_filename_extension().native();
            fs::path path = search_path / filename;
            if (std::error_code ec; fs::exists(path, ec)) {
                return get_reg().load_backend(path, silent);
            } else {
                if (ec) {
                    ANET_LOG_DEBUG("%s: posix_stat(%s) failure, error-message: %s\n", __func__, path_str(path).c_str(), ec.message().c_str());
                }
            }
        }
        return nullptr;
    }

    return get_reg().load_backend(best_path, silent);
}

void anet_backend_load_all() {
    anet_backend_load_all_from_path(nullptr);
}

void anet_backend_load_all_from_path(const char * dir_path) {
#ifdef NDEBUG
    bool silent = true;
#else
    bool silent = false;
#endif

    anet_backend_load_best("blas",     silent, dir_path);
    anet_backend_load_best("zendnn",   silent, dir_path);  // AMD ZenDNN backend
    anet_backend_load_best("zdnn",     silent, dir_path);  // IBM zDNN backend
    anet_backend_load_best("cann",     silent, dir_path);
    anet_backend_load_best("cuda",     silent, dir_path);
    anet_backend_load_best("hip",      silent, dir_path);
    anet_backend_load_best("hrx",      silent, dir_path);
    anet_backend_load_best("metal",    silent, dir_path);
    anet_backend_load_best("rpc",      silent, dir_path);
    anet_backend_load_best("sycl",     silent, dir_path);
    anet_backend_load_best("vulkan",   silent, dir_path);
    anet_backend_load_best("virtgpu",  silent, dir_path);
    anet_backend_load_best("opencl",   silent, dir_path);
    anet_backend_load_best("hexagon",  silent, dir_path);
    anet_backend_load_best("musa",     silent, dir_path);
    anet_backend_load_best("hggc",     silent, dir_path);
    anet_backend_load_best("openvino", silent, dir_path);
    anet_backend_load_best("cpu",      silent, dir_path);
    // check the environment variable ANET_BACKEND_PATH to load an out-of-tree backend
    const char * backend_path = std::getenv("ANET_BACKEND_PATH");
    if (backend_path) {
        anet_backend_load(backend_path);
    }
}
