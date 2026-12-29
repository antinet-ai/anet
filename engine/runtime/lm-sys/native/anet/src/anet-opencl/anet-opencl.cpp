#include "cl-common.h"
#include "ops.h"

#include <charconv>
#include <climits>
#include <fstream>
#include <mutex>

#if ANET_OPENCL_TARGET_VERSION >= 210 && !defined(_WIN32) && !defined(ANET_OPENCL_STATIC)
#include "libdl.h"
#endif

#ifdef ANET_OPENCL_USE_ADRENO_BIN_KERNELS
#ifdef _WIN32
#define KERNEL_LIB_NAME "adreno-opencl-kernels.dll"
#else
#define KERNEL_LIB_NAME "libadreno-opencl-kernels.so"
#endif // _WIN32

// directory of the module this code is in: the anet-opencl library, or the executable in a static build
static fs::path anet_opencl_module_dir() {
#ifdef _WIN32
    HMODULE module = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCWSTR) &anet_opencl_module_dir, &module)) {
        wchar_t path[MAX_PATH];
        const DWORD len = GetModuleFileNameW(module, path, MAX_PATH);
        if (len > 0 && len < MAX_PATH) {
            return fs::path(path).parent_path();
        }
    }
#else
    Dl_info info;
    if (dladdr((void *) &anet_opencl_module_dir, &info) && info.dli_fname && strchr(info.dli_fname, '/')) {
        return fs::path(info.dli_fname).parent_path();
    }
#endif // _WIN32
    return {};
}
#endif // ANET_OPENCL_USE_ADRENO_BIN_KERNELS

#ifdef __linux__
#include <sched.h>
#endif

extern struct anet_backend_device_i anet_backend_opencl_device_i;
static anet_backend_opencl_context * anet_cl_init(anet_backend_dev_t dev);
static bool anet_opencl_is_device_supported(anet_backend_dev_t dev);
static bool anet_cl_compute_forward(anet_backend_t backend, struct anet_tensor * tensor);

// Parses a version string of form "XX.YY ". On an error returns anet_cl_version with all zeroes.
static anet_cl_version parse_cl_version(std::string_view str) {
    size_t major_str_begin = 0;
    size_t major_str_end   = str.find(".", major_str_begin);
    if (major_str_end == std::string::npos) {
        return {};
    }

    size_t minor_str_begin = major_str_end + 1;
    size_t minor_str_end   = str.find(" ", minor_str_begin);
    if (minor_str_end == std::string::npos) {
        return {};
    }

    cl_uint version_major;
    if (std::from_chars(str.data() + major_str_begin, str.data() + major_str_end, version_major).ec != std::errc{}) {
        return {};
    }

    cl_uint version_minor;
    if (std::from_chars(str.data() + minor_str_begin, str.data() + minor_str_end, version_minor).ec != std::errc{}) {
        return {};
    }
    return { version_major, version_minor };
}

// Returns OpenCL platform's version. On an error returns anet_cl_version with all zeroes.
static anet_cl_version get_opencl_platform_version(cl_platform_id platform) {
    size_t param_size;
    CL_CHECK(clGetPlatformInfo(platform, CL_PLATFORM_VERSION, 0, nullptr, &param_size));
    std::unique_ptr<char[]> param_storage(new char[param_size]);
    CL_CHECK(clGetPlatformInfo(platform, CL_PLATFORM_VERSION, param_size, param_storage.get(), nullptr));

    auto              param_value    = std::string_view(param_storage.get(), param_size);
    const std::string version_prefix = "OpenCL ";  // Suffix: "XX.YY <platform-specific-info>"
    if (param_value.find(version_prefix) != 0) {
        return {};
    }
    param_value.remove_prefix(version_prefix.length());
    return parse_cl_version(param_value);
}

// Return a version to use in OpenCL C compilation. On an error returns anet_cl_version with all zeroes.
static anet_cl_version get_opencl_device_version(cl_device_id device) {
    size_t param_size;
    if (clGetDeviceInfo(device, CL_DEVICE_VERSION, 0, nullptr, &param_size) != CL_SUCCESS || !param_size) {
        return {};
    }
    std::unique_ptr<char[]> param_storage(new char[param_size]);
    if (clGetDeviceInfo(device, CL_DEVICE_VERSION, param_size, param_storage.get(), nullptr) != CL_SUCCESS) {
        return {};
    }

    auto param_value = std::string_view(param_storage.get(), param_size);
    const std::string version_prefix = "OpenCL ";  // "OpenCL <major>.<minor> <device-specific-info>"
    if (param_value.find(version_prefix) != 0) {
        return {};
    }
    param_value.remove_prefix(version_prefix.length());
    return parse_cl_version(param_value);
}

static anet_cl_version get_opencl_c_version(anet_cl_version platform_version, cl_device_id device) {
    size_t param_size;

#if CL_TARGET_OPENCL_VERSION >= 300
    // CL_DEVICE_OPENCL_C_ALL_VERSIONS is an OpenCL 3.0 *device* query, so gating it on the
    // *platform* version is not enough: a 3.0 platform can expose 2.0 devices, where the
    // query returns CL_INVALID_VALUE and the old CL_CHECK aborted during backend init.
    // Gate on the device version, and treat a failure as "fall back to the legacy query"
    // rather than fatal -- a device may advertise 3.0 and still refuse the property.
    const anet_cl_version device_version = get_opencl_device_version(device);
    if (platform_version.major >= 3 && device_version.major >= 3) {
        cl_int err = clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_ALL_VERSIONS, 0, nullptr, &param_size);
        if (err == CL_SUCCESS && param_size) {
            std::unique_ptr<cl_name_version[]> versions(new cl_name_version[param_size]);
            err = clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_ALL_VERSIONS, param_size, versions.get(), nullptr);
            if (err == CL_SUCCESS) {
                unsigned versions_count = param_size / sizeof(cl_name_version);

                cl_version version_max = 0;
                for (unsigned i = 0; i < versions_count; i++) {
                    version_max = std::max<cl_version>(versions[i].version, version_max);
                }

                return { CL_VERSION_MAJOR(version_max), CL_VERSION_MINOR(version_max) };
            }
        }
        // fall through to CL_DEVICE_OPENCL_C_VERSION below
    }
#else
    ANET_UNUSED(platform_version);
#endif  // CL_TARGET_OPENCL_VERSION >= 300

    if (clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_VERSION, 0, nullptr, &param_size) != CL_SUCCESS || !param_size) {
        return {};
    }

    std::unique_ptr<char[]> param_storage(new char[param_size]);
    if (clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_VERSION, param_size, param_storage.get(), nullptr) != CL_SUCCESS) {
        return {};
    }
    auto param_value = std::string_view(param_storage.get(), param_size);

    const std::string version_prefix = "OpenCL C ";  // Suffix: "XX.YY <platform-specific-info>"
    if (param_value.find(version_prefix) != 0) {
        return {};
    }
    param_value.remove_prefix(version_prefix.length());

    return parse_cl_version(param_value);
}

static ADRENO_GPU_GEN get_adreno_gpu_gen(const char *device_name) {
    if (strstr(device_name, "610") || strstr(device_name, "612") ||
        strstr(device_name, "613") || strstr(device_name, "615") ||
        strstr(device_name, "616") || strstr(device_name, "618") ||
        strstr(device_name, "619") || strstr(device_name, "620") ||
        strstr(device_name, "623") || strstr(device_name, "630") ||
        strstr(device_name, "640") ||
        strstr(device_name, "642") || strstr(device_name, "643") ||
        strstr(device_name, "644") || strstr(device_name, "650") ||
        strstr(device_name, "660") || strstr(device_name, "663") ||
        strstr(device_name, "680") || strstr(device_name, "685") ||
        strstr(device_name, "690")) {
        return ADRENO_GPU_GEN::A6X;
    }

    if (strstr(device_name, "730") ||
        strstr(device_name, "740") ||
        strstr(device_name, "750")) {
        return ADRENO_GPU_GEN::A7X;
    }

    if (strstr(device_name, "810") ||
        strstr(device_name, "830") ||
        strstr(device_name, "840") ||
        strstr(device_name, "850")) {
        return ADRENO_GPU_GEN::A8X;
    }

    if (strstr(device_name, "X1")) {
        return ADRENO_GPU_GEN::X1E;
    }

    if (strstr(device_name, "X2")) {
        return ADRENO_GPU_GEN::X2E;
    }

    return ADRENO_GPU_GEN::ADRENO_UNKNOWN;
}

static anet_cl_compiler_version get_adreno_cl_compiler_version(const char *driver_version) {
    std::string driver_ver_str(driver_version);
    ADRENO_CL_COMPILER_TYPE type = ADRENO_CL_COMPILER_TYPE::E031;
    size_t compiler_ver_pos = driver_ver_str.find("E031");
    size_t compiler_ver_len = 13;
    size_t compiler_major_offset = 5;
    size_t compiler_minor_offset = 8;
    size_t compiler_patch_offset = 11;

    if (compiler_ver_pos == std::string::npos) {
        compiler_ver_pos = driver_ver_str.find("E17");
        if (compiler_ver_pos != std::string::npos) {
            type = ADRENO_CL_COMPILER_TYPE::E17;
            compiler_ver_len = 12;
            compiler_major_offset = 4;
            compiler_minor_offset = 7;
            compiler_patch_offset = 10;
        }
    }

    if (compiler_ver_pos == std::string::npos) {
        compiler_ver_pos = driver_ver_str.find("DX");
        if (compiler_ver_pos == std::string::npos) {
            return {};
        }
        type = ADRENO_CL_COMPILER_TYPE::DX;
        compiler_ver_len = 11;
        compiler_major_offset = 3;
        compiler_minor_offset = 6;
        compiler_patch_offset = 9;
    }

    std::string compiler_ver_str = driver_ver_str.substr(compiler_ver_pos, compiler_ver_len);
    int major = std::atoi(compiler_ver_str.substr(compiler_major_offset, 2).c_str());
    int minor = std::atoi(compiler_ver_str.substr(compiler_minor_offset, 2).c_str());
    int patch = std::atoi(compiler_ver_str.substr(compiler_patch_offset, 2).c_str());
    return { type, major, minor, patch };
}

#ifdef __linux__
// keep the queue's producer and consumer off a big.LITTLE CPU's little cores.
static bool anet_cl_fast_cores(cpu_set_t * set) {
    struct fast_cores {
        cpu_set_t set;
        bool      ok;
    };

    static const fast_cores cached = [] {
        fast_cores res;
        CPU_ZERO(&res.set);

        long cap[CPU_SETSIZE] = {};
        int  n       = 0;
        long biggest = 0;

        for (int i = 0; i < CPU_SETSIZE; i++) {
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);

            std::ifstream f(path);
            long v = 0;
            if (!f || !(f >> v) || v <= 0) {
                break;
            }

            cap[n++] = v;
            biggest  = std::max(biggest, v);
        }

        for (int i = 0; i < n; i++) {
            // an empirical ratio
            if (3*cap[i] >= 2*biggest) {
                CPU_SET(i, &res.set);
            }
        }

        // Nothing to gain unless some core was actually left out.
        res.ok = CPU_COUNT(&res.set) > 0 && CPU_COUNT(&res.set) < n;
        return res;
    }();

    if (!cached.ok) {
        return false;
    }

    *set = cached.set;
    return true;
}

static bool anet_cl_pin_cores_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("ANET_OPENCL_PIN_DRIVER_CORES");
        return !env || atoi(env) != 0;
    }();
    return enabled;
}

static bool anet_cl_pin_current(cpu_set_t * prev_out) {
    cpu_set_t fast;
    cpu_set_t prev;
    if (!anet_cl_pin_cores_enabled() || !anet_cl_fast_cores(&fast) ||
        sched_getaffinity(0, sizeof(prev), &prev) != 0) {
        return false;
    }

    cpu_set_t target;
    CPU_ZERO(&target);
    for (int i = 0; i < CPU_SETSIZE; i++) {
        if (CPU_ISSET(i, &fast) && CPU_ISSET(i, &prev)) {
            CPU_SET(i, &target);
        }
    }

    // Nothing left to run on, or the thread is already confined to exactly these cores.
    if (CPU_COUNT(&target) == 0 || CPU_EQUAL(&target, &prev)) {
        return false;
    }

    if (sched_setaffinity(0, sizeof(target), &target) != 0) {
        return false;
    }

    *prev_out = prev;
    return true;
}

// Restore the caller's affinity before other backends run.
struct anet_cl_pin_self {
    cpu_set_t prev;
    bool      pinned = false;

    anet_cl_pin_self() { pinned = anet_cl_pin_current(&prev); }

    ~anet_cl_pin_self() {
        if (pinned) {
            sched_setaffinity(0, sizeof(prev), &prev);
        }
    }
};

#else

// Non-trivial constructor, so the scoped local is not flagged by -Wunused-variable (an error under
// ANET_FATAL_WARNINGS).
struct anet_cl_pin_self {
    anet_cl_pin_self() {}
};

#endif // __linux__

// Look for available and suitable devices.
static std::vector<anet_backend_device> anet_opencl_probe_devices(anet_backend_reg * reg) {
    std::vector<anet_backend_device> found_devices;

    struct cl_device;
    struct cl_platform {
        cl_platform_id id;
        unsigned number;
        char name[128];
        char vendor[128];
        struct cl_device * devices;
        unsigned n_devices;
        struct cl_device * default_device;
    };

    struct cl_device {
        struct cl_platform * platform;
        cl_device_id id;
        unsigned number;
        cl_device_type type;
        char name[128];
        char version[128];
    };

    enum { NPLAT = 16, NDEV = 16 };

    struct cl_platform platforms[NPLAT];
    unsigned n_platforms = 0;
    struct cl_device devices[NDEV];
    unsigned n_devices = 0;
    struct cl_device * default_device = NULL;
    unsigned           default_platform_number = 0;

    cl_platform_id platform_ids[NPLAT];
    if (clGetPlatformIDs(NPLAT, platform_ids, &n_platforms) != CL_SUCCESS) {
        ANET_LOG_ERROR("anet_opencl: platform IDs not available.\n");
        return found_devices;
    }

    for (unsigned i = 0; i < n_platforms; i++) {
        struct cl_platform * p = &platforms[i];
        p->number = i;
        p->id = platform_ids[i];
        CL_CHECK(clGetPlatformInfo(p->id, CL_PLATFORM_NAME, sizeof(p->name), &p->name, NULL));
        CL_CHECK(clGetPlatformInfo(p->id, CL_PLATFORM_VENDOR, sizeof(p->vendor), &p->vendor, NULL));

        cl_device_id device_ids[NDEV];
        cl_int clGetDeviceIDsError = clGetDeviceIDs(p->id, CL_DEVICE_TYPE_ALL, NDEV, device_ids, &p->n_devices);
        if (clGetDeviceIDsError == CL_DEVICE_NOT_FOUND) {
            p->n_devices = 0;
        } else {
            CL_CHECK(clGetDeviceIDsError);
        }
        p->devices = p->n_devices > 0 ? &devices[n_devices] : NULL;
        p->default_device = NULL;

        for (unsigned j = 0; j < p->n_devices; j++) {
            struct cl_device * d = &devices[n_devices];
            d->number = n_devices++;
            d->id = device_ids[j];
            d->platform = p;
            CL_CHECK(clGetDeviceInfo(d->id, CL_DEVICE_NAME, sizeof(d->name), &d->name, NULL));
            CL_CHECK(clGetDeviceInfo(d->id, CL_DEVICE_TYPE, sizeof(d->type), &d->type, NULL));
            CL_CHECK(clGetDeviceInfo(d->id, CL_DEVICE_VERSION, sizeof(d->version), &d->version, NULL));

            if (p->default_device == NULL && d->type == CL_DEVICE_TYPE_GPU) {
                p->default_device = d;
            }
        }

        if (default_device == NULL && p->default_device != NULL) {
            default_device          = p->default_device;
            default_platform_number = i;
        }
    }

    if (n_devices == 0) {
        ANET_LOG_ERROR("anet_opencl: could find any OpenCL devices.\n");
        return found_devices;
    }

    char *      user_platform_string = getenv("ANET_OPENCL_PLATFORM");
    char *      user_device_string   = getenv("ANET_OPENCL_DEVICE");
    int         user_platform_number = -1;
    int         user_device_number   = -1;
    cl_device * candidate_devices    = nullptr;
    unsigned    n_candidate_devices  = 0;

    unsigned n;
    if (user_platform_string != NULL && sscanf(user_platform_string, " %u", &n) == 1 && n < n_platforms) {
        user_platform_number = (int)n;
    }
    if (user_device_string != NULL && sscanf(user_device_string, " %u", &n) == 1 && n < n_devices) {
        user_device_number = (int)n;
    }
    if (user_platform_number != -1 && user_device_number != -1) {
        cl_platform* platform = &platforms[user_platform_number];
        if ((unsigned)user_device_number >= platform->n_devices) {
            ANET_LOG_ERROR("anet_opencl: invalid device number %d\n", user_device_number);
            exit(1);
        }
        default_device      = &platform->devices[user_device_number];
        candidate_devices   = platform->devices;
        n_candidate_devices = platform->n_devices;
    } else {
        // Choose a platform by matching a substring.
        if (user_platform_number == -1 && user_platform_string != NULL && user_platform_string[0] != 0) {
            for (unsigned i = 0; i < n_platforms; i++) {
                struct cl_platform * p = &platforms[i];
                if (strstr(p->name, user_platform_string) != NULL ||
                    strstr(p->vendor, user_platform_string) != NULL) {
                    user_platform_number = (int)i;
                    break;
                }
            }
            if (user_platform_number == -1) {
                ANET_LOG_ERROR("anet_opencl: no platform matching '%s' was found.\n", user_platform_string);
                exit(1);
            }
        }

        int                  platform_idx = user_platform_number != -1 ? user_platform_number : default_platform_number;
        struct cl_platform * p            = &platforms[platform_idx];
        candidate_devices                 = p->devices;
        n_candidate_devices               = p->n_devices;
        default_device                    = p->default_device;
        if (n_candidate_devices == 0) {
            ANET_LOG_ERROR("anet_opencl: selected platform '%s' does not have any devices.\n", p->name);
            exit(1);
        }

        if (user_device_number == -1 && user_device_string != NULL && user_device_string[0] != 0) {
            for (unsigned i = 0; i < n_candidate_devices; i++) {
                struct cl_device * d = &candidate_devices[i];
                if (strstr(d->name, user_device_string) != NULL) {
                    user_device_number = d->number;
                    break;
                }
            }
            if (user_device_number == -1) {
                ANET_LOG_ERROR("anet_opencl: no device matching '%s' was found.\n", user_device_string);
                exit(1);
            }
        }
        if (user_device_number != -1) {
            candidate_devices   = &devices[user_device_number];
            n_candidate_devices = 1;
            default_device      = &candidate_devices[0];
        }

        ANET_ASSERT(n_candidate_devices > 0);

        if (default_device == NULL) {
            default_device = &candidate_devices[0];
        }
    }

    ANET_ASSERT(n_candidate_devices != 0 && candidate_devices);

    // Put the default device in front.
    for (unsigned i = 1; i < n_candidate_devices; i++) {
        if (&candidate_devices[i] == default_device) {
            std::swap(candidate_devices[0], candidate_devices[i]);
            default_device = &candidate_devices[0];
            break;
        }
    }

    ANET_LOG_INFO("anet_opencl: selected platform: '%s'\n", default_device->platform->name);

    std::vector<cl_device_id> device_ids;
    for (auto dev = candidate_devices, dev_end = candidate_devices + n_candidate_devices; dev != dev_end; dev++) {
        device_ids.push_back(dev->id);
    }

    cl_int                err;
    cl_context            shared_context;
    cl_context_properties properties[] = { (intptr_t) CL_CONTEXT_PLATFORM, (intptr_t) default_device->platform->id, 0 };

    {
        // Driver threads created here inherit the caller's affinity.
        anet_cl_pin_self pin;
        CL_CHECK(
            (shared_context = clCreateContext(properties, device_ids.size(), device_ids.data(), NULL, NULL, &err), err));
    }

    for (auto dev = candidate_devices, dev_end = candidate_devices + n_candidate_devices; dev != dev_end; dev++) {
        ANET_LOG_INFO("\nanet_opencl: device: '%s (%s)'\n", dev->name, dev->version);

        std::string description = dev->name;
        // Older devices don't include the version number, so let's append it ourselves if it's not there.
        if (description == "QUALCOMM Adreno(TM)") {
            description += ", ";
            description += dev->version;
        }

        auto dev_ctx = std::unique_ptr<anet_backend_opencl_device_context>(new anet_backend_opencl_device_context{
            /*.platform           =*/dev->platform->id,
            /*.platform_name      =*/dev->platform->name,
            /*.device             =*/dev->id,
            /*.device_name        =*/dev->name,
            /*.device_type        =*/dev->type,
            /*.device_version     =*/dev->version,
            /*.device_description =*/description,
            /*.backend_ctx        =*/nullptr,
            /*.buffer_type        =*/{},
            /*.context            =*/shared_context,
        });

        found_devices.push_back(anet_backend_device{
            /* .iface   = */ anet_backend_opencl_device_i,
            /* .reg     = */ reg,
            /* .context = */ dev_ctx.get(),
        });

        if (!anet_opencl_is_device_supported(&found_devices.back())) {
            found_devices.pop_back();
            ANET_LOG_WARN("anet_opencl: drop unsupported device '%s'.\n", dev->name);
            continue;
        }

        g_anet_backend_opencl_dev_ctxs.push_back(std::move(dev_ctx));
    }

    if (found_devices.size()) {
        auto * dev_ctx = static_cast<anet_backend_opencl_device_context *>(found_devices.front().context);
        ANET_LOG_INFO("anet_opencl: default device: '%s (%s)'\n", dev_ctx->device_name.c_str(),
                      dev_ctx->device_version.c_str());

        if (dev_ctx->device_type != CL_DEVICE_TYPE_GPU) {
            ANET_LOG_WARN("anet_opencl: warning, the default device is not a GPU: '%s'.\n",
                          dev_ctx->device_name.c_str());
        }
    }

    return found_devices;
}

static void anet_opencl_print_backend_info(anet_backend_opencl_device_context * dev_ctx) {
    ANET_ASSERT(dev_ctx);
    ANET_ASSERT(dev_ctx->backend_ctx);

    auto * backend_ctx = dev_ctx->backend_ctx;

    ANET_LOG_INFO("anet_opencl: OpenCL device: %s\n",
        backend_ctx->device_name.c_str());
    ANET_LOG_INFO("anet_opencl: OpenCL driver: %s\n",
        backend_ctx->driver_version.c_str());
    ANET_LOG_INFO("anet_opencl: vector subgroup broadcast support: %s\n",
        backend_ctx->has_vector_subgroup_broadcast ? "true" : "false");
    ANET_LOG_INFO("anet_opencl: subgroup shuffle support: %s\n",
        backend_ctx->has_subgroup_shuffle ? "true" : "false");
    ANET_LOG_INFO("anet_opencl: device FP16 support: %s\n",
        backend_ctx->fp16_support ? "true" : "false");
    ANET_LOG_INFO("anet_opencl: khr dot product support: %s\n",
        backend_ctx->has_integer_dot ? "true" : "false");
    ANET_LOG_INFO("anet_opencl: mem base addr align: %zu\n",
        backend_ctx->alignment);
    ANET_LOG_INFO("anet_opencl: global mem size: %zu MB\n",
        backend_ctx->global_mem_size/1024/1024);
    ANET_LOG_INFO("anet_opencl: max mem alloc size: %zu MB\n",
        backend_ctx->max_alloc_size/1024/1024);
    ANET_LOG_INFO("anet_opencl: on-chip global mem size: %zu KB\n",
        backend_ctx->gmem_size/1024);
    ANET_LOG_INFO("anet_opencl: device max image buffer size (pixels): %zu\n",
        backend_ctx->image_max_buffer_size);
    ANET_LOG_INFO("anet_opencl: device max image2d size: %zu x %zu\n",
        backend_ctx->image2d_max_width, backend_ctx->image2d_max_height);
    ANET_LOG_INFO("anet_opencl: device max workgroup size: %zu\n",
        backend_ctx->max_workgroup_size);
    ANET_LOG_INFO("anet_opencl: SVM coarse grain buffer support: %s\n",
        backend_ctx->svm_caps & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER ? "true" : "false");
    ANET_LOG_INFO("anet_opencl: SVM fine grain buffer support: %s\n",
        backend_ctx->svm_caps & CL_DEVICE_SVM_FINE_GRAIN_BUFFER ? "true" : "false");
    ANET_LOG_INFO("anet_opencl: SVM fine grain system support: %s\n",
        backend_ctx->svm_caps & CL_DEVICE_SVM_FINE_GRAIN_SYSTEM ? "true" : "false");
    ANET_LOG_INFO("anet_opencl: SVM atomics support: %s\n",
        backend_ctx->svm_caps & CL_DEVICE_SVM_ATOMICS ? "true" : "false");
    ANET_LOG_INFO("anet_opencl: cl_qcom_subgroup_shuffle support: %s\n",
        backend_ctx->has_qcom_subgroup_shuffle ? "true" : "false");

    // Print out configurations
#ifdef ANET_OPENCL_SOA_Q
    ANET_LOG_INFO("anet_opencl: flattening quantized weights representation as struct of arrays (ANET_OPENCL_SOA_Q)\n");
#endif // ANET_OPENCL_SOA_Q

#ifdef ANET_OPENCL_USE_ADRENO_KERNELS
    ANET_LOG_INFO("anet_opencl: using kernels optimized for Adreno (ANET_OPENCL_USE_ADRENO_KERNELS)\n");
    if (backend_ctx->adreno_xmem_gemm_enabled) {
        ANET_LOG_INFO("anet_opencl: Adreno xmem F16xF32 GEMM enabled (temporary weight prepack)\n");
    }
#endif // ANET_OPENCL_USE_ADRENO_KERNELS

    if (backend_ctx->adreno_use_large_buffer) {
        if (!backend_ctx->adreno_has_large_buffer) {
            ANET_LOG_INFO("anet_opencl: Adreno large buffer requested but not supported by driver, will use regular buffer\n");
            backend_ctx->adreno_use_large_buffer = false;
        } else {
            ANET_LOG_INFO("anet_opencl: Adreno large buffer enabled\n");
        }
    }

    if (dev_ctx->opfilter) {
        // for information only, the actual regex object is created in anet_opencl_is_device_supported
        ANET_LOG_INFO("anet_opencl: opfilter regex = \"%s\"\n", dev_ctx->opfilter_str.c_str());
    }

#ifdef ANET_OPENCL_PROFILING
    ANET_LOG_INFO("anet_opencl: OpenCL profiling enabled\n");
#endif
}

// check if device should be accepted
static bool anet_opencl_is_device_supported(anet_backend_dev_t dev) {
    ANET_ASSERT(dev);
    ANET_ASSERT(dev->context);

    anet_backend_opencl_device_context * dev_ctx = (anet_backend_opencl_device_context *) dev->context;
    ANET_ASSERT(dev_ctx->platform);
    ANET_ASSERT(dev_ctx->device);

    if (strstr(dev_ctx->device_name.c_str(), "Adreno") ||
        strstr(dev_ctx->device_name.c_str(), "Qualcomm") ||
        strstr(dev_ctx->device_version.c_str(), "Adreno")) {
        dev_ctx->gpu_family = GPU_FAMILY::ADRENO;

        // Usually device version contains the detailed device name
        dev_ctx->adreno_gen = get_adreno_gpu_gen(dev_ctx->device_version.c_str());
        if (dev_ctx->adreno_gen == ADRENO_GPU_GEN::ADRENO_UNKNOWN) {
            dev_ctx->adreno_gen = get_adreno_gpu_gen(dev_ctx->device_name.c_str());
        }
    } else if (strstr(dev_ctx->device_name.c_str(), "Intel")) {
        dev_ctx->gpu_family = GPU_FAMILY::INTEL;
    } else {
        ANET_LOG_WARN("anet_opencl: unsupported GPU '%s'.\n", dev_ctx->device_name.c_str());
        dev_ctx->gpu_family = GPU_FAMILY::UNKNOWN;
        return false;
    }

    anet_cl_version platform_version = get_opencl_platform_version(dev_ctx->platform);

    // Check device OpenCL version, OpenCL 2.0 or above is required
    anet_cl_version opencl_c_version = get_opencl_c_version(platform_version, dev_ctx->device);
    if (opencl_c_version.major < 2) {
        ANET_LOG_WARN("anet_opencl: OpenCL 2.0 or above is required\n");
        return false;
    }

#ifdef ANET_OPENCL_USE_ADRENO_KERNELS
    if (dev_ctx->gpu_family != GPU_FAMILY::ADRENO) {
        ANET_LOG_WARN("anet_opencl: Adreno-specific kernels should not be enabled for non-Adreno GPUs; "
            "run on an Adreno GPU or recompile with CMake option `-DANET_OPENCL_USE_ADRENO_KERNELS=OFF`\n");
        return false;
    }
#endif

    size_t ext_str_size;
    CL_CHECK(clGetDeviceInfo(dev_ctx->device, CL_DEVICE_EXTENSIONS, 0, NULL, &ext_str_size));

    std::vector<char> ext_buffer(ext_str_size + 1);
    CL_CHECK(clGetDeviceInfo(dev_ctx->device, CL_DEVICE_EXTENSIONS, ext_str_size, ext_buffer.data(), NULL));
    ext_buffer[ext_str_size] = '\0';

    // Check if ext_buffer contains cl_khr_fp16
    bool fp16_support = strstr(ext_buffer.data(), "cl_khr_fp16") != NULL;
    if (!fp16_support) {
        ANET_LOG_WARN("anet_opencl: device does not support FP16\n");
        return false;
    }

    // If OpenCL 3.0 is supported, then check for cl_khr_subgroups, which becomes
    // optional in OpenCL 3.0 (cl_khr_subgroup is mandatory in OpenCL 2.x)
    if (opencl_c_version.major == 3 && strstr(ext_buffer.data(), "cl_khr_subgroups") == NULL &&
        strstr(ext_buffer.data(), "cl_intel_subgroups") == NULL) {
        ANET_LOG_WARN("anet_opencl: device does not support subgroups (cl_khr_subgroups or cl_intel_subgroups) "
            "(note that subgroups is an optional feature in OpenCL 3.0)\n");
        return false;
    }

    clGetDeviceInfo(dev_ctx->device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(size_t), &dev_ctx->global_mem_size, NULL);

    cl_uint base_align_in_bits = 0;
    cl_int err = clGetDeviceInfo(dev_ctx->device, CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof(cl_uint), &base_align_in_bits, NULL);
    if (err != CL_SUCCESS || base_align_in_bits == 0 || base_align_in_bits % 8u != 0) {
        ANET_LOG_WARN("anet_opencl: invalid device memory base address alignment (err=%d, bits=%u)\n",
            err, base_align_in_bits);
        return false;
    }
    dev_ctx->alignment = base_align_in_bits / 8u;

    cl_ulong max_alloc_size = 0;
    err = clGetDeviceInfo(dev_ctx->device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(cl_ulong), &max_alloc_size, NULL);
    if (err != CL_SUCCESS || max_alloc_size == 0) {
        ANET_LOG_WARN("anet_opencl: invalid device max mem alloc size (err=%d, size=%llu)\n",
            err, (unsigned long long) max_alloc_size);
        return false;
    }
    dev_ctx->max_alloc_size = (size_t) std::min<cl_ulong>(max_alloc_size, std::numeric_limits<size_t>::max());

    const char * str_opfilter = getenv("ANET_OPENCL_OPFILTER");
    if (str_opfilter) {
        dev_ctx->opfilter_str = str_opfilter;
        dev_ctx->opfilter = new std::regex(str_opfilter, std::regex_constants::icase);
    }

    return true;
}

// Initialize device if it is supported (returns nullptr if it is not).
static anet_backend_opencl_context * anet_cl_init(anet_backend_dev_t dev) {
    ANET_ASSERT(dev);
    ANET_ASSERT(dev->context);

    anet_backend_opencl_device_context * dev_ctx = (anet_backend_opencl_device_context *) dev->context;
    ANET_ASSERT(dev_ctx->platform);
    ANET_ASSERT(dev_ctx->device);

    if (dev_ctx->backend_ctx) {
        return dev_ctx->backend_ctx;
    }

    auto backend_ctx        = std::make_unique<anet_backend_opencl_context>();
    backend_ctx->device     = dev_ctx->device;
    backend_ctx->gpu_family = GPU_FAMILY::UNKNOWN;

    // ref_count get increased in anet_backend_opencl_device_init
    // This function is also used to retrieve backend context, so we don't want
    // to increase ref_count for each call. We only want to increase ref_count
    // when the associated device is initialized
    backend_ctx->ref_count  = 0;

    backend_ctx->gpu_family = dev_ctx->gpu_family;
    backend_ctx->adreno_gen = dev_ctx->adreno_gen;
    if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO) {
        anet_cl_init_fa_dims_table();

        // Use wave size of 64 for all Adreno GPUs.
        backend_ctx->adreno_wave_size = 64;
    }

    // Populate backend device name
    backend_ctx->device_name = dev_ctx->device_name;

    // A local ref of cl_device_id for convenience
    cl_device_id device = backend_ctx->device;

    anet_cl_version platform_version = get_opencl_platform_version(dev_ctx->platform);
    anet_cl_version opencl_c_version = get_opencl_c_version(platform_version, device);

    backend_ctx->platform_version = platform_version;
    backend_ctx->opencl_c_version = opencl_c_version;

    // Check driver version
    size_t driver_version_str_size;
    CL_CHECK(clGetDeviceInfo(device, CL_DRIVER_VERSION, 0, NULL, &driver_version_str_size));
    std::vector<char> driver_version(driver_version_str_size + 1);
    CL_CHECK(clGetDeviceInfo(device, CL_DRIVER_VERSION, driver_version_str_size, driver_version.data(), NULL));
    driver_version[driver_version_str_size] = '\0';
    backend_ctx->driver_version = driver_version.data();

    backend_ctx->adreno_cl_compiler_version = get_adreno_cl_compiler_version(driver_version.data());
    // Newer Adreno 850 drivers report the compiler as a changelist ("build: 900.0
    // Compiler 7327125/3") rather than "E17.51.xx", which leaves the version unparsed and
    // every E17 workaround off. It is the same compiler family, so treat an unparsed 850
    // as E17.
    if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO && backend_ctx->adreno_cl_compiler_version.major < 0 &&
        strstr(backend_ctx->device_name.c_str(), "850")) {
        backend_ctx->adreno_cl_compiler_version = { ADRENO_CL_COMPILER_TYPE::E17, -1, -1, -1 };
    }

    // The Adreno 642L compiler (E031.38.01) fails (CL_OUT_OF_HOST_MEMORY or a segfault) on a program
    // where any kernel follows one that calls a subgroup builtin, so build one program per kernel.
    // Same version boundary as the mul_mv_q4_0_f32_1d_8x_flat skip in ops/mul_mat.cpp.
    backend_ctx->split_kernel_programs =
        backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
        backend_ctx->adreno_cl_compiler_version.type == E031 &&
        !backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 38, 11, 0);

    // Forces the per-kernel program split on any device, so a wrong ANET_CL_ONLY index (which
    // surfaces as -46 at clCreateKernel) can be caught without the hardware that needs the split.
    // No effect on a normal run.
    if (const char * e = getenv("ANET_OPENCL_SPLIT_PROGRAMS")) {
        if (e[0] != '\0') {
            backend_ctx->split_kernel_programs = (atoi(e) != 0);
            ANET_LOG_INFO("anet_opencl: split_kernel_programs forced %s by "
                          "ANET_OPENCL_SPLIT_PROGRAMS\n",
                          backend_ctx->split_kernel_programs ? "on" : "off");
        }
    }
    backend_ctx->has_vector_subgroup_broadcast =
        (backend_ctx->adreno_cl_compiler_version.type == E031 && backend_ctx->adreno_cl_compiler_version.major >= 47) ||
        (backend_ctx->adreno_cl_compiler_version.type == DX   && backend_ctx->adreno_cl_compiler_version.major >= 17) ||
        (backend_ctx->adreno_cl_compiler_version.type == E17);

    // The q6_K flat mul_mat miscompile is a defect of the older E031 compilers, not a
    // property of any GPU generation: it reproduces on E031.38 (Adreno 642L) and E031.41
    // (Adreno 740) and is fixed by E031.45 (Adreno 619). Gate on the compiler so parts
    // that do not need the workarounds do not pay for them. The explicit type check is
    // required: newer_than_or_same() is false for every non-E031 compiler, so negating it
    // alone would enable the workarounds on E17/DX.
    backend_ctx->q6_k_flat_old_compiler =
        backend_ctx->adreno_cl_compiler_version.type == E031 &&
        !backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 45, 0, 0);

    size_t ext_str_size;
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, 0, NULL, &ext_str_size));
    std::vector<char> ext_buffer(ext_str_size + 1);
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, ext_str_size, ext_buffer.data(), NULL));
    ext_buffer[ext_str_size] = '\0'; // ensure it is null terminated

    // check support for qcom_subgroup_shuffle
    if (strstr(ext_buffer.data(), "cl_qcom_subgroup_shuffle") != NULL) {
        backend_ctx->has_qcom_subgroup_shuffle = true;
    }

    // Check if ext_buffer contains cl_khr_fp16
    backend_ctx->fp16_support = strstr(ext_buffer.data(), "cl_khr_fp16") != NULL;

    // check Adreno large buffer support
    backend_ctx->adreno_has_large_buffer = strstr(ext_buffer.data(), "cl_qcom_large_buffer") != NULL;

    // cooperative matrix (Adreno 850): decides FLASH_ATTN_EXT support before the kernels are built
    {
        const char * e = getenv("ANET_OPENCL_FA_COOPMAT");
        backend_ctx->fa_coopmat_possible =
            strstr(ext_buffer.data(), "cl_qcom_kernel_cooperative_matrix") != NULL &&
            strstr(backend_ctx->device_name.c_str(), "850") != NULL && !(e && e[0] == '0');
        ANET_LOG_INFO("anet_opencl: cl_qcom_kernel_cooperative_matrix %s, coopmat FA %s\n",
            strstr(ext_buffer.data(), "cl_qcom_kernel_cooperative_matrix") ? "present" : "absent",
            backend_ctx->fa_coopmat_possible ? "on" : "off");
    }

    // on-chip global memory
    if (strstr(ext_buffer.data(), "cl_qcom_onchip_global_memory") != NULL) {
        CL_CHECK(clGetDeviceInfo(device, 0x41A4 /* CL_DEVICE_ONCHIP_GLOBAL_MEM_SIZE_QCOM */, sizeof(size_t), &backend_ctx->gmem_size, NULL));
    }

    // subgroup shuffle support (N_SPLIT>1 FA kernel)
    backend_ctx->has_qcom_subgroup_shuffle = strstr(ext_buffer.data(), "cl_qcom_subgroup_shuffle") != NULL;
    backend_ctx->has_khr_subgroup_shuffle = strstr(ext_buffer.data(), "cl_khr_subgroup_shuffle") != NULL;
    backend_ctx->has_subgroup_shuffle = backend_ctx->has_khr_subgroup_shuffle || backend_ctx->has_qcom_subgroup_shuffle;

    // check for cl_khr_integer_dot_product
    // cl_qcom_dot_product8 uses signed * unsigned
    // while cl_khr_integer_dot_product uses signed * signed -- we stick with khr for now
    backend_ctx->has_integer_dot =
        strstr(ext_buffer.data(), "cl_khr_integer_dot_product") != NULL;

    backend_ctx->alignment       = dev_ctx->alignment;
    backend_ctx->global_mem_size = dev_ctx->global_mem_size;
    backend_ctx->max_alloc_size  = dev_ctx->max_alloc_size;
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE_MAX_BUFFER_SIZE, sizeof(size_t), &backend_ctx->image_max_buffer_size, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE2D_MAX_WIDTH, sizeof(size_t), &backend_ctx->image2d_max_width, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE2D_MAX_HEIGHT, sizeof(size_t), &backend_ctx->image2d_max_height, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE3D_MAX_WIDTH, sizeof(size_t), &backend_ctx->image3d_max_width, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE3D_MAX_HEIGHT, sizeof(size_t), &backend_ctx->image3d_max_height, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_IMAGE3D_MAX_DEPTH, sizeof(size_t), &backend_ctx->image3d_max_depth, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(size_t), &backend_ctx->max_workgroup_size, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(cl_ulong), &backend_ctx->local_mem_size, NULL));
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_SVM_CAPABILITIES, sizeof(cl_device_svm_capabilities), &backend_ctx->svm_caps, 0));

    if (opencl_c_version.major >= 3) {
        // Assume it is not available for 3.0, since it is optional in 3.0.
        // If compiling against 3.0, then we can query.
        backend_ctx->non_uniform_workgroups = false;
#if CL_TARGET_OPENCL_VERSION >= 300
        CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT, sizeof(cl_bool),
                                 &backend_ctx->non_uniform_workgroups, 0));
#endif
    } else {
        ANET_ASSERT(opencl_c_version.major == 2);
        // Non-uniform workgroup sizes is mandatory feature in v2.x.
        backend_ctx->non_uniform_workgroups = true;
    }

#ifdef ANET_OPENCL_USE_ADRENO_KERNELS
    // Adreno xmem F16xF32 GEMM, default on adreno, opt out with ANET_OPENCL_ADRENO_XMEM_GEMM=0.
    // This helps models with f16 attention weights, e.g., gpt-oss-20b-f16
    {
        const char * xmem_env = getenv("ANET_OPENCL_ADRENO_XMEM_GEMM");
        backend_ctx->adreno_xmem_gemm_enabled = backend_ctx->gpu_family == GPU_FAMILY::ADRENO &&
                                                (xmem_env ? atoi(xmem_env) != 0 : true);
    }
#endif

    // determine whether to use large buffer for Adreno
    backend_ctx->adreno_use_large_buffer = getenv("ANET_OPENCL_ADRENO_USE_LARGE_BUFFER") != nullptr &&
                                           backend_ctx->gpu_family == GPU_FAMILY::ADRENO;

#if ANET_OPENCL_TARGET_VERSION >= 210
#if defined(_WIN32) || defined(ANET_OPENCL_STATIC)
    backend_ctx->get_kernel_sub_group_info = clGetKernelSubGroupInfo;
#else
    backend_ctx->get_kernel_sub_group_info = reinterpret_cast<decltype(&clGetKernelSubGroupInfo)>(dl_get_sym(RTLD_DEFAULT, "clGetKernelSubGroupInfo"));
#endif
#endif

#if ANET_OPENCL_TARGET_VERSION >= 300
#if defined(_WIN32) || defined(ANET_OPENCL_STATIC)
    backend_ctx->create_buffer_with_properties = clCreateBufferWithProperties;
#else
    backend_ctx->create_buffer_with_properties = reinterpret_cast<decltype(&clCreateBufferWithProperties)>(dl_get_sym(RTLD_DEFAULT, "clCreateBufferWithProperties"));
#endif
#endif

    backend_ctx->kernel_compile_opts = anet_opencl_make_compile_opts(backend_ctx.get());
    CL_CHECK(clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS,
                            sizeof(backend_ctx->fa.compute_units), &backend_ctx->fa.compute_units, NULL));

    // ragged moe, unspecified or non-zero means enabled, set to 0 to disable
    static const char * ragged_fp16_env = getenv("ANET_OPENCL_MOE_RAGGED_FP16");
    backend_ctx->adreno_use_moe_ragged = (ragged_fp16_env == NULL) ? 1 : (atoi(ragged_fp16_env) != 0);

    // ragged moe, tile-skip granularity (columns per skip-group): 8 = quarter (default),
    // 16 = half (legacy), 32 = disabled. Override with ANET_OPENCL_MOE_RAGGED_GRAN={8,16,32}
    static const char * ragged_gran_env = getenv("ANET_OPENCL_MOE_RAGGED_GRAN");
    backend_ctx->adreno_moe_ragged_skip_gran = (ragged_gran_env != NULL) ? atoi(ragged_gran_env) : 8;

    // whether fuse moe combine
    static const char * fuse_moe_bias_glu_env = getenv("ANET_OPENCL_FUSE_MOE_BIAS_GLU");
    backend_ctx->fuse_moe_bias_glu = fuse_moe_bias_glu_env == NULL ? 1 : (atoi(fuse_moe_bias_glu_env) != 0);

    static const char * fuse_moe_bias_combine_env = getenv("ANET_OPENCL_FUSE_MOE_BIAS_COMBINE");
    backend_ctx->fuse_moe_bias_combine = fuse_moe_bias_combine_env == NULL ? 1 : (atoi(fuse_moe_bias_combine_env) != 0);

    static const char * fuse_moe_combine_env = getenv("ANET_OPENCL_FUSE_MOE_COMBINE");
    backend_ctx->fuse_moe_combine = fuse_moe_combine_env == NULL ? 1 : (atoi(fuse_moe_combine_env) != 0);

    // ragged moe dp4 variant
    static const char * ragged_dp4_env = getenv("ANET_OPENCL_MOE_RAGGED");
    backend_ctx->adreno_use_moe_ragged_dp4 = ragged_dp4_env == NULL ? 1 : (atoi(ragged_dp4_env) != 0);

#ifdef ANET_OPENCL_USE_ADRENO_BIN_KERNELS
    // try loading adreno binary kernels if enabled
    // if fails to load, builtin kernels will be used
    {
        dl_handle * kernel_lib_handle = nullptr;
        // a bare name is not searched for next to the backend (dlopen: not at all; LoadLibrary: only
        // next to the executable), so try that directory first
        const fs::path module_dir = anet_opencl_module_dir();
        if (!module_dir.empty()) {
            kernel_lib_handle = dl_load_library(module_dir / KERNEL_LIB_NAME);
        }
        if (!kernel_lib_handle) {
            kernel_lib_handle = dl_load_library(KERNEL_LIB_NAME);
        }
        backend_ctx->adreno_use_bin_kernels = false;

        if (kernel_lib_handle) {
            backend_ctx->get_adreno_bin_kernel_func = (get_adreno_bin_kernel_func_t)dl_get_sym(kernel_lib_handle, "get_adreno_kernels");
            if (backend_ctx->get_adreno_bin_kernel_func) {
                ANET_LOG_INFO("anet_opencl: loaded bin kernel library %s\n", KERNEL_LIB_NAME);
                backend_ctx->adreno_use_bin_kernels = true;
            } else {
                ANET_LOG_INFO("anet_opencl: bin kernel library %s is invalid, will use builtin kernels\n", KERNEL_LIB_NAME);
            }
        } else {
            ANET_LOG_INFO("anet_opencl: failed to load %s, will use builtin kernels\n", KERNEL_LIB_NAME);
        }
    }
#endif // ANET_OPENCL_USE_ADRENO_BIN_KERNELS

    cl_int err;

    // A local ref of cl_context for convenience
    cl_context context = backend_ctx->context = dev_ctx->context;

    //CL_CHECK((queue = clCreateCommandQueue(context, device, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, &err),
    //    (err != CL_INVALID_QUEUE_PROPERTIES && err != CL_INVALID_VALUE ? err :
    //    (queue = clCreateCommandQueue(context, device, 0, &err), err)
    //)));
    cl_command_queue_properties command_queue_props = 0;
#ifdef ANET_OPENCL_PROFILING
    command_queue_props |= CL_QUEUE_PROFILING_ENABLE;
#endif
    CL_CHECK((backend_ctx->queue = clCreateCommandQueue(context, device, command_queue_props, &err), err));

    // delay kernel loading until the first buffer is created
    // load_cl_kernels(backend_ctx.get());

#ifdef ANET_OPENCL_USE_ADRENO_KERNELS
    // Allocate the intermediate buffer for transposed activations
    size_t required_B_d_bytes = 45088768;

    // Ensure the buffer size does not exceed the maximum allocation size
    size_t max_B_d_bytes = MIN(required_B_d_bytes, backend_ctx->max_alloc_size);
    if (required_B_d_bytes > backend_ctx->max_alloc_size) {
        ANET_LOG_WARN("anet_opencl: B_d buffer size reduced from %zu to %zu due to device limitations.\n",
                      required_B_d_bytes, max_B_d_bytes);
    }

    backend_ctx->prealloc_act_trans.allocate(context, max_B_d_bytes);
#endif // ANET_OPENCL_USE_ADRENO_KERNELS

    backend_ctx->disable_fusion = getenv("ANET_OPENCL_DISABLE_FUSION") != nullptr;
    if (const char * env = getenv("ANET_OPENCL_FUSE_MM_GLU")) {
        backend_ctx->fuse_mm_glu = atoi(env) != 0;
    }
    if (const char * env = getenv("ANET_OPENCL_FUSE_RMS_ADD")) {
        backend_ctx->fuse_rms_add = atoi(env) != 0;
    }
    if (const char * env = getenv("ANET_OPENCL_FUSE_GDN_CACHE")) {
        backend_ctx->fuse_gdn_cache = atoi(env) != 0;
    }
    if (const char * env = getenv("ANET_OPENCL_FUSE_GDN_STATE")) {
        backend_ctx->fuse_gdn_state = atoi(env) != 0;
    }
    if (const char * env = getenv("ANET_OPENCL_F16_MROW")) {
        backend_ctx->f16_mrow = atoi(env) != 0;
    }
    if (const char * env = getenv("ANET_OPENCL_F16_MROW_RPT")) {
        const int v = atoi(env);
        backend_ctx->f16_mrow_rpt = (v == 2 || v == 4 || v == 8 || v == 16) ? v : 1;
    }

    dev_ctx->backend_ctx = backend_ctx.release();
    return dev_ctx->backend_ctx;
}

static void anet_cl_free(anet_backend_t backend) {
    anet_backend_opencl_context * ctx = (anet_backend_opencl_context *) backend->context;
    ctx->free();
}

//------------------------------------------------------------------------------
// Backend API
//------------------------------------------------------------------------------

//
// backend
//
static const char * anet_backend_opencl_name(anet_backend_t backend) {
    return "OpenCL";

    UNUSED(backend);
}

static void anet_backend_opencl_free(anet_backend_t backend) {
    anet_cl_free(backend);
}

static void anet_backend_opencl_set_tensor_async(anet_backend_t backend, anet_tensor * tensor, const void * data, size_t offset, size_t size) {
    ANET_UNUSED(backend);
    ANET_UNUSED(tensor);
    ANET_UNUSED(data);
    ANET_UNUSED(offset);
    ANET_UNUSED(size);
}

static void anet_backend_opencl_get_tensor_async(anet_backend_t backend, const anet_tensor * tensor, void * data, size_t offset, size_t size) {
    ANET_UNUSED(backend);
    ANET_UNUSED(tensor);
    ANET_UNUSED(data);
    ANET_UNUSED(offset);
    ANET_UNUSED(size);
}

static bool anet_backend_opencl_cpy_tensor_async(anet_backend_t backend, const anet_tensor * src, anet_tensor * dst) {
    ANET_UNUSED(backend);
    ANET_UNUSED(src);
    ANET_UNUSED(dst);
    return false;
}

static void anet_backend_opencl_synchronize(anet_backend_t backend) {
    auto * backend_ctx = static_cast<anet_backend_opencl_context *>(backend->context);

    cl_event evt;
    CL_CHECK(clEnqueueBarrierWithWaitList(backend_ctx->queue, 0, nullptr, &evt));
    CL_CHECK(clWaitForEvents(1, &evt));
    CL_CHECK(clReleaseEvent(evt));
}

// True if two tensors share a device buffer with overlapping byte ranges. The pool
// allocator may place a fused op's output over a sequentially-dead input (safe for the
// original separate kernels, but a read/write race inside one fused kernel).
// Also true when it cannot check: a missing tensor, extra or device buffer, or a quantized type (its extra is another struct).
static bool anet_cl_tensors_overlap(const anet_tensor * a, const anet_tensor * b) {
    if (!a || !b || !a->extra || !b->extra ||
        anet_is_quantized(a->type) || anet_is_quantized(b->type)) {
        return true;
    }

    const anet_tensor_extra_cl * ea = (const anet_tensor_extra_cl *) a->extra;
    const anet_tensor_extra_cl * eb = (const anet_tensor_extra_cl *) b->extra;

    if (!ea->data_device || !eb->data_device) {
        return true;
    }

    if (ea->data_device != eb->data_device) {
        return false;
    }
    const cl_ulong a0 = ea->offset + a->view_offs;
    const cl_ulong b0 = eb->offset + b->view_offs;
    return a0 < b0 + anet_nbytes(b) && b0 < a0 + anet_nbytes(a);
}

// Detect the MoE combine epilogue: router-weight MUL ([n_embd,k,nt] * [1,k,nt]) followed
// by k VIEWs of it and a (k-1)-long ADD reduction chain producing [n_embd, nt]. When it
// matches (and the output does not alias the inputs), the whole subgraph collapses to one
// weighted-sum-across-experts kernel.
static bool anet_opencl_can_fuse_moe_combine(const struct anet_cgraph * cgraph, int node_idx,
                                             const anet_tensor ** out_final_add) {
    const anet_tensor * mul = cgraph->nodes[node_idx];
    if (mul->op != ANET_OP_MUL) { return false; }
    const anet_tensor * experts = mul->src[0];
    const anet_tensor * weights = mul->src[1];
    if (!experts || !weights) { return false; }
    if (experts->type != ANET_TYPE_F32 || weights->type != ANET_TYPE_F32 || mul->type != ANET_TYPE_F32) { return false; }

    const int64_t n_embd = experts->ne[0];
    const int64_t k      = experts->ne[1];
    const int64_t nt     = experts->ne[2];
    if (k < 2 || k > 64 || experts->ne[3] != 1 || n_embd % 4 != 0) { return false; }
    if (weights->ne[0] != 1 || weights->ne[1] != k || weights->ne[2] != nt || weights->ne[3] != 1) { return false; }
    if (mul->ne[0] != n_embd || mul->ne[1] != k || mul->ne[2] != nt) { return false; }
    // the fused kernel needs contiguous experts/weights and a contiguous 2D dst
    if (!anet_is_contiguous(experts) || !anet_is_contiguous(weights)) { return false; }

    const int n_nodes = 1 + (int)k + (int)(k - 1);  // MUL + k*VIEW + (k-1)*ADD
    if (n_nodes >= 32) { return false; }
    if (node_idx + n_nodes > cgraph->n_nodes) { return false; }

    enum anet_op ops[1 + 64 + 63];
    int n = 0;
    ops[n++] = ANET_OP_MUL;
    for (int j = 0; j < (int)k;     ++j) { ops[n++] = ANET_OP_VIEW; }
    for (int j = 0; j < (int)k - 1; ++j) { ops[n++] = ANET_OP_ADD;  }
    const int outs[] = { node_idx + n_nodes - 1 };
    if (!anet_can_fuse_subgraph(cgraph, node_idx, n_nodes, ops, outs, 1)) { return false; }

    for (int j = 0; j < (int)k; ++j) {
        const anet_tensor * vw = cgraph->nodes[node_idx + 1 + j];
        if (vw->op != ANET_OP_VIEW || vw->src[0] != mul || vw->ne[0] != n_embd || vw->ne[1] != nt) { return false; }
    }
    const anet_tensor * final_add = cgraph->nodes[node_idx + n_nodes - 1];
    if (final_add->op != ANET_OP_ADD || final_add->type != ANET_TYPE_F32 ||
        final_add->ne[0] != n_embd || final_add->ne[1] != nt || final_add->ne[2] != 1) { return false; }
    if (!anet_is_contiguous(final_add)) { return false; }
    // the fused kernel reads experts + writes final_add in one pass; bail if the
    // pool allocator overlapped the output with the (large) experts input -- would race.
    // The small weights input is copied to a private scratch in the dispatch, so its own
    // aliasing with the output is handled there and does not block the fusion.
    if (anet_cl_tensors_overlap(experts, final_add)) { return false; }

    *out_final_add = final_add;
    return true;
}

// Detect the gpt-oss MoE bias+activation epilogue on the PREFILL path:
// {MUL_MAT_ID(gate), ADD_ID(gate_bias), MUL_MAT_ID(up), ADD_ID(up_bias), GLU(swiglu_oai)}.
// The two matmuls still run as their own dispatches (the prefill GEMM is the vendor's);
// what collapses is the epilogue - both add_id passes are in-place read-modify-writes of a
// tensor the GLU immediately reads again, so they are three full passes over the same
// [n_ff, n_expert_used, n_tokens] f32 tensor where one suffices.
//
// The decode counterpart is handled by the mxfp4 fused GEMV arm in anet_opencl_can_fuse,
// which folds the matmul too; this one deliberately fires only when that cannot (ne[2] > 1).
static bool anet_opencl_can_fuse_moe_bias_glu(const struct anet_cgraph * cgraph, int node_idx) {
    if (node_idx + 4 >= cgraph->n_nodes) {
        return false;
    }

    const enum anet_op mg_ops[] = { ANET_OP_MUL_MAT_ID, ANET_OP_ADD_ID, ANET_OP_MUL_MAT_ID, ANET_OP_ADD_ID, ANET_OP_GLU };
    const int          mg_out[] = { node_idx + 4 };
    if (!anet_can_fuse_subgraph(cgraph, node_idx, 5, mg_ops, mg_out, 1)) {
        return false;
    }

    const anet_tensor * gmm = cgraph->nodes[node_idx];
    const anet_tensor * gad = cgraph->nodes[node_idx+1];
    const anet_tensor * umm = cgraph->nodes[node_idx+2];
    const anet_tensor * uad = cgraph->nodes[node_idx+3];
    const anet_tensor * glu = cgraph->nodes[node_idx+4];

    if (anet_get_glu_op(glu) != ANET_GLU_OP_SWIGLU_OAI) {
        return false;
    }
    // Prefill only - at one token the mxfp4 arm above folds the matmul as well.
    if (gmm->src[1]->ne[2] == 1) {
        return false;
    }
    // Wiring: both matmuls share the activation and the expert selection, each add_id
    // biases its own matmul, and the GLU consumes the two biased results as separate
    // operands (so the same-buffer ne00_off/ne10_off split path is not in play).
    if (gad->src[0] != gmm || uad->src[0] != umm ||
        glu->src[0] != gad || glu->src[1] != uad ||
        umm->src[1] != gmm->src[1] || umm->src[2] != gmm->src[2]) {
        return false;
    }
    // A swapped GLU would exchange the gate/up roles the fused kernel hard-codes.
    if (anet_get_op_params_i32(glu, 1)) {
        return false;
    }
    if (gad->type != ANET_TYPE_F32 || uad->type != ANET_TYPE_F32 || glu->type != ANET_TYPE_F32) {
        return false;
    }
    if (!gad->src[1] || gad->src[1]->type != ANET_TYPE_F32 ||
        !uad->src[1] || uad->src[1]->type != ANET_TYPE_F32) {
        return false;
    }
    if (!gad->src[2] || gad->src[2]->type != ANET_TYPE_I32 || uad->src[2] != gad->src[2]) {
        return false;
    }
    // Full width on both operands: the kernel writes one output element per input pair.
    if (!anet_are_same_shape(gad, uad) || glu->ne[0] != gad->ne[0] ||
        glu->ne[1] != gad->ne[1] || glu->ne[2] != gad->ne[2] || glu->ne[3] != gad->ne[3]) {
        return false;
    }
    if (gad->ne[3] != 1) {
        return false;
    }
    // The destination is addressed by (expert slot, token) rather than the GLU's flat row
    // walk; those agree only for a contiguous destination.
    if (!anet_is_contiguous(glu) || !anet_is_contiguous(gmm) || !anet_is_contiguous(umm)) {
        return false;
    }
    return true;
}

static bool anet_opencl_can_fuse_moe_bias_combine(const struct anet_cgraph * cgraph, int node_idx,
                                                  const anet_tensor ** out_final_add) {
    if (node_idx + 1 >= cgraph->n_nodes) {
        return false;
    }
    const anet_tensor * add = cgraph->nodes[node_idx];
    if (add->op != ANET_OP_ADD_ID) {
        return false;
    }
    const anet_tensor * mul = cgraph->nodes[node_idx+1];
    if (mul->op != ANET_OP_MUL || mul->src[0] != add) {
        return false;
    }

    const anet_tensor * final_add = NULL;
    if (!anet_opencl_can_fuse_moe_combine(cgraph, node_idx+1, &final_add)) {
        return false;
    }

    const anet_tensor * raw  = add->src[0];
    const anet_tensor * bias = add->src[1];
    const anet_tensor * ids  = add->src[2];
    if (!raw || !bias || !ids) {
        return false;
    }
    if (raw->type != ANET_TYPE_F32 || bias->type != ANET_TYPE_F32 ||
        ids->type != ANET_TYPE_I32 || add->type != ANET_TYPE_F32) {
        return false;
    }
    // The combine reads the raw matmul output with the strides it computed from the
    // add_id result, so the two must have the same layout.
    if (!anet_are_same_shape(raw, add) || !anet_is_contiguous(raw)) {
        return false;
    }
    if (raw->nb[1] != add->nb[1] || raw->nb[2] != add->nb[2]) {
        return false;
    }
    // ids is indexed as [expert slot, token]; the combine walks the same two axes.
    if (ids->ne[0] < add->ne[1] || ids->ne[1] < add->ne[2]) {
        return false;
    }

    // Whole-run escape check: ADD_ID + MUL + k VIEWs + (k-1) ADDs, only the last node escapes.
    const int k       = (int)add->ne[1];
    const int n_nodes = 2 + k + (k - 1);
    if (n_nodes >= 32 || node_idx + n_nodes > cgraph->n_nodes) {
        return false;
    }
    enum anet_op ops[32];
    int n = 0;
    ops[n++] = ANET_OP_ADD_ID;
    ops[n++] = ANET_OP_MUL;
    for (int j = 0; j < k;     ++j) ops[n++] = ANET_OP_VIEW;
    for (int j = 0; j < k - 1; ++j) ops[n++] = ANET_OP_ADD;
    const int outs[] = { node_idx + n_nodes - 1 };
    if (!anet_can_fuse_subgraph(cgraph, node_idx, n_nodes, ops, outs, 1)) {
        return false;
    }

    *out_final_add = final_add;
    return true;
}

static bool anet_opencl_can_fuse(const anet_backend_opencl_context * backend_ctx, const struct anet_cgraph * cgraph, int node_idx, std::initializer_list<enum anet_op> ops) {

    // glu(mul_mat(Wg,x), mul_mat(Wu,x)) - the FFN gate/up GEMVs + GLU. This is a
    // non-linear subgraph (up does NOT consume gate), so the contiguous
    // anet_can_fuse below rejects it; use anet_can_fuse_subgraph with the glu as
    // the sole output and validate the edges explicitly. q4_K decode only;
    // byte-identical to the per-op path.
    if (ops.size() == 3 && ops.begin()[0] == ANET_OP_MUL_MAT &&
        ops.begin()[1] == ANET_OP_MUL_MAT && ops.begin()[2] == ANET_OP_GLU) {
        const enum anet_op glu_ops[] = { ANET_OP_MUL_MAT, ANET_OP_MUL_MAT, ANET_OP_GLU };
        const int          glu_out[] = { node_idx + 2 };
        if (!anet_can_fuse_subgraph(cgraph, node_idx, 3, glu_ops, glu_out, 1)) {
            return false;
        }

        const anet_tensor *gate = cgraph->nodes[node_idx];
        const anet_tensor *up   = cgraph->nodes[node_idx+1];
        const anet_tensor *glu  = cgraph->nodes[node_idx+2];

        if (anet_get_src_scale(gate, 0) || anet_get_src_scale(up, 0)) {
            return false;
        }

        // decode GEMV path only (single token); prefill GEMM is separate
        if (gate->ne[1] != 1 || up->ne[1] != 1) {
            return false;
        }
        // both projections must be q4_K weights, f32 activation/output
        if (gate->src[0]->type != ANET_TYPE_Q4_K || up->src[0]->type != ANET_TYPE_Q4_K ||
            gate->src[1]->type != ANET_TYPE_F32  || up->src[1]->type != ANET_TYPE_F32  ||
            gate->type != ANET_TYPE_F32 || up->type != ANET_TYPE_F32 || glu->type != ANET_TYPE_F32) {
            return false;
        }
        // gate and up must share the same activation and have matching shape/stride
        if (gate->src[1] != up->src[1] ||
            !anet_are_same_shape(gate->src[0], up->src[0]) ||
            !anet_are_same_stride(gate->src[0], up->src[0])) {
            return false;
        }
        // GLU must read gate as src[0] and up as src[1], no swap (the fused
        // epilogue applies the activation to gate, multiplies by up)
        if (glu->src[0] != gate || glu->src[1] != up) {
            return false;
        }
        if (anet_get_op_params_i32(glu, 1) /* swapped */) {
            return false;
        }
        // SWIGLU only: with GEGLU (gemma-4 E4B Q4_K_M) the fused kernel's single-token perplexity is
        // 442 vs 99 unfused on the Adreno 850, growing with the K split, while the op test passes
        if (anet_get_glu_op(glu) != ANET_GLU_OP_SWIGLU) {
            return false;
        }
        // the fused kernel reads the standard noshuffle image layout; the tiled
        // layout packs weights differently -> defer those to the per-op path
        if (use_q4k_tiled(backend_ctx, gate->src[0]) || use_q4k_tiled(backend_ctx, up->src[0])) {
            return false;
        }
        // q4_K bin kernel requires 32b transposed layout, not compatible with the fused gemv
        if (use_q4_k_bin_kernels(backend_ctx, gate->src[0]) || use_q4_k_bin_kernels(backend_ctx, up->src[0])) {
            return false;
        }
        // that noshuffle layout is only produced at set_tensor time when
        // use_adreno_kernels() accepts the weight (ne0 >= 512 && ne1 >= 512).
        // Smaller weights stay in the plain q4_K layout, which this kernel would
        // misread -> defer them to the per-op path. Real FFN gate/up weights are
        // far above the threshold, so production dispatch is unchanged.
        if (!use_adreno_kernels(backend_ctx, gate->src[0]) ||
            !use_adreno_kernels(backend_ctx, up->src[0])) {
            return false;
        }
        // In the unfused graph only the gate/up GEMVs read the activation, so the
        // allocator may place the GLU output over it. The fused kernel reads the
        // activation while it writes that output, so workgroups that finish early
        // overwrite input that others still read -> keep the per-op path then.
        if (anet_cl_tensors_overlap(gate->src[1], glu)) {
            return false;
        }
        return true;
    }

    if (!anet_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if (ops.size() == 2 && ops.begin()[0] == ANET_OP_RMS_NORM && ops.begin()[1] == ANET_OP_MUL) {
        const anet_tensor *rms_norm = cgraph->nodes[node_idx];
        const anet_tensor *mul      = cgraph->nodes[node_idx+1];
        const anet_tensor *w        = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

        // rms_norm only supports f32
        if (rms_norm->src[0]->type != ANET_TYPE_F32 || rms_norm->type != ANET_TYPE_F32 ||
            mul->src[0]->type != ANET_TYPE_F32 ||
            mul->src[1]->type != ANET_TYPE_F32 ||
            mul->type != ANET_TYPE_F32) {
            return false;
        }

        // if rms_norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] &&
            !anet_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }
        // the kernel reads w as float4 and broadcasts it by whole float4s
        if (w->ne[0] % 4 != 0) {
            return false;
        }

        // rms_norm assumes contiguous rows
        if (!anet_is_contiguous_rows(mul->src[0]) || !anet_is_contiguous_rows(mul->src[1])) {
            return false;
        }
    } else if (ops.size() == 3 && ops.begin()[0] == ANET_OP_NORM && ops.begin()[1] == ANET_OP_MUL && ops.begin()[2] == ANET_OP_ADD) {
        const anet_tensor *norm = cgraph->nodes[node_idx];
        const anet_tensor *mul  = cgraph->nodes[node_idx+1];
        const anet_tensor *add  = cgraph->nodes[node_idx+2];
        const anet_tensor *w    = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        const anet_tensor *b    = add->src[0] == mul  ? add->src[1] : add->src[0];

        // norm fusion only supports F32
        if (norm->src[0]->type != ANET_TYPE_F32 || w->type != ANET_TYPE_F32 || b->type != ANET_TYPE_F32) {
            return false;
        }

        if (norm->src[0]->ne[0] % 4 != 0) {
            return false;
        }

        if (!anet_is_contiguous(norm->src[0]) || !anet_is_contiguous(w) || !anet_is_contiguous(b)) {
            return false;
        }
        // the kernel writes the norm's shape and reads full w and b rows (rows may broadcast)
        if (!anet_are_same_shape(add, norm) ||
            w->ne[0] != norm->ne[0] || b->ne[0] != norm->ne[0]) {
            return false;
        }
    } else if (ops.size() == 3 && ops.begin()[0] == ANET_OP_RMS_NORM && ops.begin()[1] == ANET_OP_MUL && ops.begin()[2] == ANET_OP_ADD) {
        // rms_norm(x) * w + b, fused (residual). Mirrors the RMS_NORM+MUL gate
        // plus the residual-add operand's constraints.
        const anet_tensor *rms_norm = cgraph->nodes[node_idx];
        const anet_tensor *mul      = cgraph->nodes[node_idx+1];
        const anet_tensor *add      = cgraph->nodes[node_idx+2];
        const anet_tensor *w        = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        const anet_tensor *b        = add->src[0] == mul      ? add->src[1] : add->src[0];

        if (rms_norm->src[0]->type != ANET_TYPE_F32 || rms_norm->type != ANET_TYPE_F32 ||
            w->type != ANET_TYPE_F32 || mul->type != ANET_TYPE_F32 ||
            b->type != ANET_TYPE_F32 || add->type != ANET_TYPE_F32) {
            return false;
        }
        if (rms_norm->src[0]->ne[0] % 4 != 0) {
            return false;
        }
        // the kernel reads w as float4 and broadcasts it by whole float4s
        if (w->ne[0] % 4 != 0) {
            return false;
        }
        // if rms_norm is the B operand of mul, broadcast is not handled
        if (rms_norm == mul->src[1] && !anet_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }
        // the residual must match the normed output shape (no add broadcast)
        if (!anet_are_same_shape(b, add)) {
            return false;
        }
        // rms_norm assumes contiguous rows
        if (!anet_is_contiguous_rows(mul->src[0]) || !anet_is_contiguous_rows(mul->src[1]) ||
            !anet_is_contiguous_rows(b)) {
            return false;
        }
    } else if (ops.size() == 3 && ops.begin()[0] == ANET_OP_GROUP_NORM && ops.begin()[1] == ANET_OP_MUL && ops.begin()[2] == ANET_OP_ADD) {
        const anet_tensor *gn = cgraph->nodes[node_idx];
        const anet_tensor *mul = cgraph->nodes[node_idx+1];
        const anet_tensor *add = cgraph->nodes[node_idx+2];
        const anet_tensor *w   = mul->src[0] == gn ? mul->src[1] : mul->src[0];
        const anet_tensor *b   = add->src[0] == mul ? add->src[1] : add->src[0];

        if (gn->src[0]->type != ANET_TYPE_F32 || w->type != ANET_TYPE_F32 || b->type != ANET_TYPE_F32) {
            return false;
        }

        if (!anet_is_contiguous(gn->src[0]) || !anet_is_contiguous(w) || !anet_is_contiguous(b)) {
            return false;
        }
        // The kernel reads w and b at the same index as the input.
        if (!anet_are_same_shape(w, gn) || !anet_are_same_shape(b, gn)) {
            return false;
        }
        // A shifted output can overwrite input or weight values that another group still needs.
        if ((gn->src[0]->data != add->data && anet_cl_tensors_overlap(gn->src[0], add)) ||
            (w->data != add->data && anet_cl_tensors_overlap(w, add))) {
            return false;
        }
    }

    return true;
}

static bool anet_opencl_node_is_noop(const anet_tensor * node) {
    return anet_is_empty(node) || node->op == ANET_OP_RESHAPE || node->op == ANET_OP_TRANSPOSE ||
           node->op == ANET_OP_VIEW || node->op == ANET_OP_PERMUTE || node->op == ANET_OP_NONE;
}

// gemma-4 per-layer block: MUL_MAT(inp_gate) -> GELU -> MUL(inp_this_layer) as one small
// f16 GEMV with a GELU*gate epilogue (anet_cl_mul_mv_f16_pl). No-op view nodes between the
// ops are skipped. In the layers after the output rows are selected, a GET_ROWS that makes
// the gate sits between the GELU and the MUL; it does not depend on the GEMV, so it is run
// first. Returns the index of the MUL (the last node handled), or -1.
static int anet_opencl_try_pl_gelu_mul(anet_backend_t backend, const struct anet_cgraph * cgraph, int i) {
    static const bool off = [] { const char * e = getenv("ANET_OPENCL_FUSE_PL_GELU"); return e && e[0] == '0'; }();
    if (off) {
        return -1;
    }
    int idx[4];
    int got = 0;
    for (int j = i; j < cgraph->n_nodes && got < 4; ++j) {
        if (j > i && anet_opencl_node_is_noop(cgraph->nodes[j])) { continue; }
        idx[got++] = j;
    }
    if (got < 3) {
        return -1;
    }
    anet_tensor * pre = nullptr; // the GET_ROWS that makes the gate, if any
    if (got == 4 && cgraph->nodes[idx[2]]->op == ANET_OP_GET_ROWS) {
        pre    = cgraph->nodes[idx[2]];
        idx[2] = idx[3];
    }
    const enum anet_op ops[3] = { ANET_OP_MUL_MAT, ANET_OP_UNARY, ANET_OP_MUL };
    if (!anet_can_fuse_ext(cgraph, idx, ops, 3)) {
        return -1;
    }
    const anet_tensor * mm  = cgraph->nodes[idx[0]];
    const anet_tensor * un  = cgraph->nodes[idx[1]];
    anet_tensor       * mul = cgraph->nodes[idx[2]];
    if (anet_get_unary_op(un) != ANET_UNARY_OP_GELU || un->src[0] != mm || mul->src[0] != un) {
        return -1;
    }
    const anet_tensor * x    = mm->src[1];
    const anet_tensor * gate = mul->src[1];
    if (gate->type != ANET_TYPE_F32 || !anet_is_contiguous(gate) || !anet_are_same_shape(gate, mul)) {
        return -1;
    }
    // every work-group reads all of x, and gate[r] is read where dst[r] is written:
    // the output may not overlap either (the pool allocator can reuse a dead buffer)
    if (anet_cl_tensors_overlap(mul, x) || anet_cl_tensors_overlap(mul, gate)) {
        return -1;
    }
    anet_tensor          tmp;
    anet_tensor_extra_cl tmp_extra;
    const anet_tensor * w = anet_cl_f16_shadow_view(mm->src[0], &tmp, &tmp_extra);
    if (w->type != ANET_TYPE_F16) {
        return -1;
    }
    if (pre != nullptr) {
        // run ahead of the GEMV: it must make the gate, read neither GEMV result, and
        // not land on x (x may be dead by the GET_ROWS, so its buffer can be reused)
        if (pre != gate || pre->src[0] == mm || pre->src[0] == un || pre->src[1] == mm || pre->src[1] == un ||
            anet_cl_tensors_overlap(pre, x) || !anet_cl_compute_forward(backend, pre)) {
            return -1;
        }
    }
    // on a decline the caller runs the nodes one by one; an early GET_ROWS is simply redone
    return anet_cl_mul_mv_f16_pl(backend, w, x, mul, gate) ? idx[2] : -1;
}

static anet_status anet_backend_opencl_graph_compute(anet_backend_t backend, anet_cgraph * cgraph) {
    anet_backend_opencl_context *backend_ctx = (anet_backend_opencl_context *)backend->context;
    // a routing tensor of an earlier graph may share an address with one of this graph
    backend_ctx->moe_reorder_ids = nullptr;

    anet_cl_pin_self pin;

    // nodes folded into a later node's dispatch: the get_rows that gathers a
    // gated_delta_net input state runs before the gdn, so it is marked up front
    std::vector<char> skip_node(cgraph->n_nodes, 0);
    if (!backend_ctx->disable_fusion && backend_ctx->fuse_gdn_state) {
        anet_opencl_mark_gdn_state_fusions(backend_ctx, cgraph, skip_node);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        anet_tensor * node = cgraph->nodes[i];

        // NOTE: this may oversynchronize by synchronizing with
        //       backends/devices which don't compute 'cgraph's
        //       dependencies.
        sync_with_other_backends(backend);

        if (anet_is_empty(node) || node->op == ANET_OP_RESHAPE || node->op == ANET_OP_TRANSPOSE || node->op == ANET_OP_VIEW || node->op == ANET_OP_PERMUTE || node->op == ANET_OP_NONE) {
            continue;
        }

        if ((node->flags & ANET_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        if (skip_node[i]) {
            continue;
        }

        if (!backend_ctx->disable_fusion && node->op == ANET_OP_MUL_MAT &&
            backend_ctx->mul_mat.kernel_mul_mv_f16_f32_pl[0][0] != nullptr) {
            const int last = anet_opencl_try_pl_gelu_mul(backend, cgraph, i);
            if (last > 0) {
                i = last;
                continue;
            }
        }

        if (!backend_ctx->disable_fusion && anet_opencl_can_fuse(backend_ctx, cgraph, i, { ANET_OP_NORM, ANET_OP_MUL, ANET_OP_ADD })) {
            anet_opencl_op_norm_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }
        if (!backend_ctx->disable_fusion && anet_opencl_can_fuse(backend_ctx, cgraph, i, { ANET_OP_GROUP_NORM, ANET_OP_MUL, ANET_OP_ADD })) {
            anet_opencl_op_group_norm_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }
        // Fuse the MoE combine: router-weight mul + cross-expert add chain ->
        // one weighted-sum-across-experts kernel.
        // Fold the gpt-oss MoE bias epilogue: add_id(gate_bias) + add_id(up_bias) +
        // glu(swiglu_oai) -> one kernel, leaving the two matmuls as their own dispatches.
        // Both add_ids are in-place passes over a tensor the GLU reads again, so this
        // drops two full read+write passes per layer. Opt out ANET_OPENCL_FUSE_MOE_BIAS_GLU=0.
        if (backend_ctx->fuse_moe_bias_glu && !backend_ctx->disable_fusion &&
            anet_opencl_can_fuse_moe_bias_glu(cgraph, i)) {
            anet_cl_moe_bias_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2],
                                       cgraph->nodes[i+3], cgraph->nodes[i+4]);
            i += 4;
            continue;
        }

        // Fold the MoE down-projection bias into the combine: add_id(down_bias) + the whole
        // combine subgraph -> one kernel. Checked before the plain combine arm so the longer
        // pattern wins. Opt out ANET_OPENCL_FUSE_MOE_BIAS_COMBINE=0.
        if (backend_ctx->fuse_moe_bias_combine && backend_ctx->fuse_moe_combine &&
            !backend_ctx->disable_fusion) {
            const anet_tensor * bias_combine_out = nullptr;
            if (anet_opencl_can_fuse_moe_bias_combine(cgraph, i, &bias_combine_out)) {
                anet_cl_moe_bias_combine_fused(backend, node, cgraph->nodes[i+1], bias_combine_out);
                i += 2 * (int)node->ne[1];   // ADD_ID + MUL + k VIEWs + (k-1) ADDs
                continue;
            }
        }

        if (backend_ctx->fuse_moe_combine && !backend_ctx->disable_fusion) {
            const anet_tensor * combine_out = nullptr;
            if (anet_opencl_can_fuse_moe_combine(cgraph, i, &combine_out)) {
                anet_cl_moe_combine_fused(backend, node, combine_out);
                i += 2 * (int)node->ne[1] - 1;   // skip the k VIEWs + (k-1) ADDs
                continue;
            }
        }

        // add + rms_norm + mul(weight): the residual add before every pre-norm. Opt out with
        // ANET_OPENCL_FUSE_ADD_RMS=0.
        static const bool fuse_add_rms = []{
            const char * e = std::getenv("ANET_OPENCL_FUSE_ADD_RMS");
            return !(e && e[0] == '0');
        }();
        if (fuse_add_rms && !backend_ctx->disable_fusion && anet_opencl_can_fuse_add_rms_norm(backend_ctx, cgraph, i)) {
            anet_opencl_op_add_rms_norm_mul_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }

        // Fuse rms_norm + mul(weight) + add(residual). Checked before the
        // rms_norm+mul fuse so the 3-op pattern wins over its 2-op prefix.
        // Default on, opt-out ANET_OPENCL_FUSE_RMS_ADD=0.
        if (!backend_ctx->disable_fusion && backend_ctx->fuse_rms_add &&
            anet_opencl_can_fuse(backend_ctx, cgraph, i, { ANET_OP_RMS_NORM, ANET_OP_MUL, ANET_OP_ADD })) {
            anet_opencl_op_rms_norm_mul_add_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }
        if (!backend_ctx->disable_fusion && anet_opencl_can_fuse(backend_ctx, cgraph, i, { ANET_OP_RMS_NORM, ANET_OP_MUL })) {
            anet_opencl_op_rms_norm_fused(backend, node, cgraph->nodes[i+1]);
            i++;
            continue;
        }
        // Fuse mul_mat(Wg,x) + mul_mat(Wu,x) + glu - fold the FFN's two decode
        // GEMVs and the GLU into one dispatch. q4_K only (guarded below); the
        // fused kernel uses the same accumulation/reduction order and the same
        // scalar GLU formula -> coherent. Default on, opt-out ANET_OPENCL_FUSE_MM_GLU=0.
#ifdef ANET_OPENCL_USE_ADRENO_KERNELS
        // The fused executor (anet_cl_mul_mat_q4_k_glu_fused) is image-path /
        // Adreno-only (ANET_ABORT on the non-Adreno #else); gate the dispatch to
        // match so the FFN GLU subgraph stays dormant on Intel/other drivers.
        if (backend_ctx->fuse_mm_glu && !backend_ctx->disable_fusion &&
            anet_opencl_can_fuse(backend_ctx, cgraph, i, { ANET_OP_MUL_MAT, ANET_OP_MUL_MAT, ANET_OP_GLU })) {
            anet_cl_mul_mat_q4_K_glu_fused(backend, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
            i += 2;
            continue;
        }
#endif
        // gated_delta_net + the cpy that scatters its state snapshots into the recurrent cache:
        // the kernel writes them there itself and the cpy is skipped. Input side: the kernel
        // reads the state from the cache and the get_rows marked above is skipped.
        if (!backend_ctx->disable_fusion && node->op == ANET_OP_GATED_DELTA_NET &&
            (backend_ctx->fuse_gdn_cache || backend_ctx->fuse_gdn_state)) {
            anet_opencl_gdn_fused fused;
            const int skip = backend_ctx->fuse_gdn_cache ? anet_opencl_try_gdn_cache_fusion(backend_ctx, cgraph, i, fused) : 0;
            bool state_fused = false;
            if (backend_ctx->fuse_gdn_state) {
                const int gr_idx = anet_opencl_try_gdn_state_fusion(backend_ctx, cgraph, i, fused);
                state_fused = gr_idx >= 0 && skip_node[gr_idx];
            }
            if (!state_fused) {
                fused.state_rows       = nullptr;
                fused.state_ids        = nullptr;
                fused.state_row_stride = 0;
            }
            if (skip > 0 || state_fused) {
                anet_cl_gated_delta_net_recurrent(backend, node, &fused, 0, nullptr, 0);
                i += skip;
                continue;
            }
        }

        bool ok = anet_cl_compute_forward(backend, node);
        if (!ok) {
            ANET_LOG_ERROR("%s: error: op not supported %s (%s)\n", __func__, node->name, anet_op_name(node->op));
        }
        ANET_ASSERT(ok);
    }

    return ANET_STATUS_SUCCESS;
}

// The optimized gemm and gemv kernels are used for large matrices without batch.
// tensor is the quantized weights matrix.
static bool anet_opencl_supports_op(anet_backend_dev_t dev, const struct anet_tensor * op) {
    anet_backend_opencl_device_context * dev_ctx     = (anet_backend_opencl_device_context *)dev->context;
    anet_backend_opencl_context *        backend_ctx = dev_ctx->backend_ctx;

    // reject ops that match the opfilter regex
    if (dev_ctx->opfilter && std::regex_match(std::string(anet_op_desc(op)), *dev_ctx->opfilter)) {
        return false;
    }

    switch (op->op) {
        case ANET_OP_NONE:
            return true;
        case ANET_OP_GET_ROWS:
            switch (op->src[0]->type) {
                case ANET_TYPE_I32:
                    return op->type == ANET_TYPE_I32;
                case ANET_TYPE_F32:
                case ANET_TYPE_F16:
                    return true;
                case ANET_TYPE_Q4_0:
#ifdef ANET_OPENCL_SOA_Q
                    // We do not support flattened Q4_0 (and possibly other Q's)
                    return false;
#else // ANET_OPENCL_SOA_Q
                    return true;
#endif // ANET_OPENCL_SOA_Q
                case ANET_TYPE_Q8_0:
                    return true;
                default:
                    return false;
            }
        case ANET_OP_SET_ROWS:
            {
                // TODO: add support
#pragma message("TODO: implement BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL support")
                if (op->src[0]->type != ANET_TYPE_F32) {
                    return false;
                }
                switch (op->type) {
                    case ANET_TYPE_F16:
                    case ANET_TYPE_F32:
                    case ANET_TYPE_Q8_0:
                    case ANET_TYPE_Q4_0:
                        return (op->src[1]->type == ANET_TYPE_I64 || op->src[1]->type == ANET_TYPE_I32);
                    default:
                        return false;
                }
            }
        case ANET_OP_CPY:
        case ANET_OP_DUP:
        case ANET_OP_CONT:
            switch (op->src[0]->type) {
                case ANET_TYPE_F32:
                    switch (op->type) {
                        case ANET_TYPE_I32:
                        case ANET_TYPE_F16:
                        case ANET_TYPE_F32:
                            return true;
                        case ANET_TYPE_Q8_0:
                        case ANET_TYPE_Q4_0: {
                            // whole blocks from contiguous source rows into a contiguous destination
                            const anet_tensor * dst = op->op == ANET_OP_CPY ? op->src[1] : op;
#ifdef ANET_OPENCL_USE_ADRENO_KERNELS
                            // a whole q4_0 tensor uploaded with set_tensor has the Adreno weight layout, which anet_cl_cpy cannot write
                            if (op->type == ANET_TYPE_Q4_0 && anet_cl_is_q4_0_soa(dst)) {
                                const anet_tensor * base = dst->view_src != nullptr ? dst->view_src : dst;
                                if (use_adreno_kernels(backend_ctx, base) || use_adreno_moe_kernels(backend_ctx, base)) {
                                    return false;
                                }
                            }
#endif
                            return op->src[0]->nb[0] == sizeof(float) && op->src[0]->ne[0] % 32 == 0 && anet_is_contiguous(dst);
                        }
                        default:
                            return false;
                    }
                case ANET_TYPE_F16:
                    switch (op->type) {
                        case ANET_TYPE_F16:
                        case ANET_TYPE_F32:
                            return true;
                        default:
                            return false;
                    }
                case ANET_TYPE_I32:
                    switch (op->type) {
                        case ANET_TYPE_F32:
                        case ANET_TYPE_I32:
                            return true;
                        default:
                            return false;
                    }
                default:
                    return false;
            }
        case ANET_OP_SET: {
            return (op->type == ANET_TYPE_F32 || op->type == ANET_TYPE_I32) &&
                    op->type == op->src[0]->type &&
                    op->type == op->src[1]->type;
        }
        case ANET_OP_SCALE:
            return (op->type == ANET_TYPE_F32 || op->type == ANET_TYPE_F16) &&
                   op->src[0]->type == op->type && anet_is_contiguous_rows(op->src[0]);
        case ANET_OP_ADD:
            if (op->type == ANET_TYPE_F16) {
                const bool src0_ok = op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_F32;
                const bool src1_ok = op->src[1]->type == ANET_TYPE_F16 || op->src[1]->type == ANET_TYPE_F32;
                if (src0_ok && src1_ok) {
                    return true;
                }
            }
        case ANET_OP_MUL:
        case ANET_OP_DIV:
        case ANET_OP_SUB:
            return (op->src[0]->type == op->src[1]->type) &&
                   (op->src[0]->type == op->type) &&
                   (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16);
        case ANET_OP_ADD_ID:
            return op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_LOG:
            return op->src[0]->type == op->type && (op->type == ANET_TYPE_F32 || op->type == ANET_TYPE_F16);
        case ANET_OP_LEAKY_RELU:
            return op->type == ANET_TYPE_F32 && op->src[0]->type == ANET_TYPE_F32 &&
                   anet_is_contiguous(op->src[0]) && anet_is_contiguous(op);
        case ANET_OP_SQR:
        case ANET_OP_SQRT:
            return (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16) &&
                    anet_is_contiguous(op->src[0]);
        case ANET_OP_UNARY:
            switch (anet_get_unary_op(op)) {
                case ANET_UNARY_OP_SILU:
                    return op->src[0]->type == op->type &&
                           (op->type == ANET_TYPE_F32 || op->type == ANET_TYPE_F16);
                case ANET_UNARY_OP_XIELU:
                    for (int64_t ne : op->src[0]->ne) {
                        if (ne > INT_MAX) {
                            return false;
                        }
                    }
                    return op->src[0]->type == op->type &&
                           (op->type == ANET_TYPE_F32 || op->type == ANET_TYPE_F16);
                case ANET_UNARY_OP_GELU:
                case ANET_UNARY_OP_RELU:
                case ANET_UNARY_OP_GELU_ERF:
                case ANET_UNARY_OP_GELU_QUICK:
                    return anet_is_contiguous(op->src[0]) && op->src[0]->type == ANET_TYPE_F32;
                case ANET_UNARY_OP_SIGMOID:
                    return op->src[0]->type == op->type &&
                           (op->type == ANET_TYPE_F32 || op->type == ANET_TYPE_F16 || op->type == ANET_TYPE_BF16);
                case ANET_UNARY_OP_TANH:
                case ANET_UNARY_OP_NEG:
                case ANET_UNARY_OP_EXP:
                    // Adreno F16 exp/expm1 overflow even post-half->float convert.
                    return op->src[0]->type == ANET_TYPE_F32;
                case ANET_UNARY_OP_EXPM1:
                    return op->src[0]->type == ANET_TYPE_F32;
                case ANET_UNARY_OP_ABS:
                case ANET_UNARY_OP_SGN:
                case ANET_UNARY_OP_STEP:
                case ANET_UNARY_OP_ELU:
                case ANET_UNARY_OP_HARDSWISH:
                case ANET_UNARY_OP_HARDSIGMOID:
                case ANET_UNARY_OP_FLOOR:
                case ANET_UNARY_OP_CEIL:
                case ANET_UNARY_OP_ROUND:
                case ANET_UNARY_OP_TRUNC:
                    return op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16;
                case ANET_UNARY_OP_SOFTPLUS:
                    return op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16;
                default:
                    return false;
            }
        case ANET_OP_GLU:
            switch (anet_get_glu_op(op)) {
                case ANET_GLU_OP_GEGLU:
                case ANET_GLU_OP_REGLU:
                case ANET_GLU_OP_SWIGLU:
                case ANET_GLU_OP_SWIGLU_OAI:
                case ANET_GLU_OP_GEGLU_ERF:
                case ANET_GLU_OP_GEGLU_QUICK:
                case ANET_GLU_OP_SWIGLU_CLAMP:
                    return anet_is_contiguous_1(op->src[0]) && (op->type == ANET_TYPE_F32 || op->type == ANET_TYPE_F16);
                default:
                    return false;
            }
        case ANET_OP_TRI:
            return op->type == ANET_TYPE_F32 && anet_is_contiguous(op);
        case ANET_OP_FILL:
            return (op->type == ANET_TYPE_F32 || op->type == ANET_TYPE_F16) && anet_is_contiguous(op);
        case ANET_OP_ARANGE:
            return op->type == ANET_TYPE_F32;
        case ANET_OP_CLAMP:
            return op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_SOFT_MAX:
        case ANET_OP_NORM:
            return true;
        case ANET_OP_RMS_NORM:
            return op->src[0]->type == ANET_TYPE_F32 && op->ne[0] % 4 == 0 && anet_is_contiguous_rows(op->src[0]);
        case ANET_OP_L2_NORM:
            return anet_is_contiguous_rows(op->src[0]);
        case ANET_OP_REPEAT:
            switch (op->type) {
                case ANET_TYPE_F32:
                case ANET_TYPE_F16:
                case ANET_TYPE_I32:
                case ANET_TYPE_I16:
                case ANET_TYPE_BF16:
                    return op->src[0]->type == op->type;
                default:
                    return false;
            }
        case ANET_OP_PAD_REFLECT_1D: {
            const anet_tensor * src0 = op->src[0];
            const int32_t left = anet_get_op_params_i32(op, 0);
            const int32_t right = anet_get_op_params_i32(op, 1);
            if (src0->type != ANET_TYPE_F32 || op->type != ANET_TYPE_F32 ||
                !anet_is_contiguous(src0) || !anet_is_contiguous(op) ||
                left < 0 || right < 0 || left >= src0->ne[0] || right >= src0->ne[0] ||
                op->ne[0] < src0->ne[0] || op->ne[0] - src0->ne[0] != (int64_t) left + right ||
                op->ne[1] != src0->ne[1] || op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) {
                return false;
            }
            anet_cl_load_kernels_pad(backend_ctx);
            return backend_ctx->pad.kernel_pad_reflect_1d != nullptr;
        }
        case ANET_OP_PAD:
            // TODO: add circular padding support for opencl, see
            if (anet_get_op_params_i32(op, 8) != 0) {
                return false;
            }
            return op->src[0]->type == ANET_TYPE_F32 && op->type == ANET_TYPE_F32;
        case ANET_OP_UPSCALE: {
            anet_scale_mode mode = (anet_scale_mode)(anet_get_op_params_i32(op, 0) & 0xFF);
            const bool antialias = (anet_scale_mode)(anet_get_op_params_i32(op, 0) & ANET_SCALE_FLAG_ANTIALIAS);
            return op->src[0]->type == ANET_TYPE_F32 && op->type == ANET_TYPE_F32 &&
                   (mode == ANET_SCALE_MODE_NEAREST || mode == ANET_SCALE_MODE_BILINEAR) && !antialias;
        }
        case ANET_OP_CONV_2D:
            return (op->src[0]->type == ANET_TYPE_F16 && op->src[1]->type == ANET_TYPE_F16 && op->type == ANET_TYPE_F16) ||
                   (op->src[0]->type == ANET_TYPE_F32 && op->src[1]->type == ANET_TYPE_F32 && op->type == ANET_TYPE_F32) ||
                   (op->src[0]->type == ANET_TYPE_F16 && op->src[1]->type == ANET_TYPE_F32 && op->type == ANET_TYPE_F32);
        case ANET_OP_CONV_2D_DW:
            return op->src[1]->type == ANET_TYPE_F32 && op->type == ANET_TYPE_F32 &&
                   op->src[0]->nb[0] == anet_type_size(op->src[0]->type) &&
                   op->src[1]->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16);
        case ANET_OP_CONV_3D:
            return (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16) &&
                   op->src[1]->type == ANET_TYPE_F32 && op->type == ANET_TYPE_F32;
        case ANET_OP_SSM_CONV:
            return (op->src[0]->type == ANET_TYPE_F32 && op->src[1]->type == ANET_TYPE_F32 && op->type == ANET_TYPE_F32);
        case ANET_OP_SSM_SCAN: {
                if (op->type != ANET_TYPE_F32 || op->src[0]->type != ANET_TYPE_F32 ||
                    op->src[1]->type != ANET_TYPE_F32 || op->src[2]->type != ANET_TYPE_F32 ||
                    op->src[3]->type != ANET_TYPE_F32 || op->src[4]->type != ANET_TYPE_F32 ||
                    op->src[5]->type != ANET_TYPE_F32 || op->src[6]->type != ANET_TYPE_I32) {
                    return false;
                }

                const int64_t d_state = op->src[0]->ne[0];
                return d_state >= 1 && d_state <= 256 && (d_state & (d_state - 1)) == 0;
            }
        case ANET_OP_GATED_DELTA_NET:
            {
                // Match the Vulkan backend: only F32 -> F32, S_v in {16, 32, 64, 128}.
                if (op->src[0]->type != ANET_TYPE_F32 || op->type != ANET_TYPE_F32) {
                    return false;
                }
                const int64_t S_v = op->src[2]->ne[0];
                return S_v == 16 || S_v == 32 || S_v == 64 || S_v == 128;
            }
        case ANET_OP_CONCAT:
            {
                const anet_type t = op->src[0]->type;
                return op->src[1]->type == t && op->type == t &&
                       !anet_is_quantized(t) && anet_blck_size(t) == 1 &&
                       (anet_type_size(t) == 1 || anet_type_size(t) == 2 ||
                        anet_type_size(t) == 4 || anet_type_size(t) == 8);
            }
        case ANET_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == ANET_TYPE_F32 && op->type == ANET_TYPE_F32;
        case ANET_OP_GROUP_NORM:
            return op->src[0]->type == ANET_TYPE_F32 && op->type == ANET_TYPE_F32 &&
                   anet_is_contiguous(op->src[0]) && op->op_params[0] > 0 &&
                   op->ne[3] > 0 && anet_nelements(op) / op->ne[3] <= INT_MAX;
        case ANET_OP_MUL_MAT:
            if (op->type != ANET_TYPE_F32) { // the kernels write an F32 result
                return false;
            }
            if (anet_prec_get_src(op, 1) == ANET_PREC_BF16 || anet_prec_get_src(op, 1) == ANET_PREC_F32) {
                return false;
            }
            // an IQ expert stack stays AoS for MUL_MAT_ID; MUL_MAT runs the dense AoS GEMV on it
            if (anet_cl_iq_moe_aos(op->src[0])) {
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous_rows(op->src[1]);
            }
            if (anet_cl_mul_mat_can_use_fwht(backend_ctx, op)) {
                return true;
            }
            if (op->src[0]->type == ANET_TYPE_F16) {
                return true;
            } else if (op->src[0]->type == ANET_TYPE_BF16) {
                return true;
            } else if (op->src[0]->type == ANET_TYPE_F32) {
                return op->src[1]->type == ANET_TYPE_F32;
            } else if (op->src[0]->type == ANET_TYPE_Q1_0) {
                return op->src[1]->type == ANET_TYPE_F32;
            } else if (op->src[0]->type == ANET_TYPE_Q4_0) {
                // Non-contig src0 routes through on-device dequant-to-f16.
                return op->src[1]->type == ANET_TYPE_F32;
            } else if (op->src[0]->type == ANET_TYPE_IQ2_XXS) {
                const anet_tensor * weight = op->src[0]->view_src;
                if (weight && anet_cl_iq2_xxs_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == ANET_TYPE_IQ2_XS) {
                const anet_tensor * weight = op->src[0]->view_src;
                if (weight && anet_cl_iq2_xs_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == ANET_TYPE_IQ2_S) {
                const anet_tensor * weight = op->src[0]->view_src;
                if (weight && anet_cl_iq2_s_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == ANET_TYPE_Q2_0) {
                const anet_tensor * weight = op->src[0]->view_src;
                if (weight && anet_cl_q2_0_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == ANET_TYPE_IQ1_S) {
                const anet_tensor * weight = op->src[0]->view_src;
                if (weight && anet_cl_iq1_s_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == ANET_TYPE_IQ1_M) {
                const anet_tensor * weight = op->src[0]->view_src;
                if (weight && anet_cl_iq1_m_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == ANET_TYPE_IQ3_S) {
                const anet_tensor * weight = op->src[0]->view_src;
                if (weight && anet_cl_iq3_s_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == ANET_TYPE_IQ3_XXS) {
                const anet_tensor * weight = op->src[0]->view_src;
                if (weight && anet_cl_iq3_xxs_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == ANET_TYPE_IQ4_XS) {
                const anet_tensor * weight = op->src[0]->view_src;
                if (weight && anet_cl_iq4_xs_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == ANET_TYPE_Q3_K) {
                const anet_tensor * weight = op->src[0]->view_src;
                if (weight && anet_cl_q3_k_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == ANET_TYPE_Q2_K) {
                const anet_tensor * weight = op->src[0]->view_src;
                if (weight && anet_cl_q2_k_use_noshuffle(backend_ctx, weight)) {
                    return false;
                }
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == ANET_TYPE_Q4_1 ||
                       op->src[0]->type == ANET_TYPE_Q5_0  || op->src[0]->type == ANET_TYPE_Q5_1 ||
                       op->src[0]->type == ANET_TYPE_MXFP4 ||
                       op->src[0]->type == ANET_TYPE_IQ4_NL ||
                       op->src[0]->type == ANET_TYPE_Q4_K  ||
                       op->src[0]->type == ANET_TYPE_Q5_K  ||
                       op->src[0]->type == ANET_TYPE_Q6_K) {
                // The E031.41 compiler (usually with A7x) miscompiles the flat K-quant
                // GEMV kernels (kernel_mul_mv_q*_K_f32_flat) and makes lm_head run much
                // slower than it should. So, make it fallback to CPU to preserve performance
                // for this compiler series.
                static const char * a7x_lmhead_env = getenv("ANET_OPENCL_A7X_LMHEAD_CPU");
                static const bool   a7x_lmhead_cpu = (a7x_lmhead_env == nullptr || a7x_lmhead_env[0] != '0');
                if (a7x_lmhead_cpu &&
                    backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X &&
                    (op->src[0]->type == ANET_TYPE_Q4_K || op->src[0]->type == ANET_TYPE_Q5_K ||
                     op->src[0]->type == ANET_TYPE_Q6_K) &&
                    op->src[0]->ne[1] >= 32768) {   // vocab-scale weight; no FFN/attn weight is this tall
                    return false;
                }
                // a permuted src1 is copied to a contiguous buffer
                return op->src[1]->type == ANET_TYPE_F32 && anet_is_contiguous(op->src[0]) && anet_is_contiguous_rows(op->src[1]);
            } else if (op->src[0]->type == ANET_TYPE_Q8_0) {
                // anet_cl_mul_mat_q8_0_f32_adreno now honors src1/dst view_offs (the
                // activation sub-buffer starts at offset1 and the kernels take offsetd),
                // so a broadcast q8_0 matmul (src1 batch > src0 batch, e.g. Qwen3.5-9B-UD
                // / Qwen3.6-35B q8_0 GDN ssm_out) runs on GPU via the per-slice broadcast
                // iteration in anet_cl_mul_mat. No special-casing needed.
                return op->src[1]->type == ANET_TYPE_F32;
            }
            return false;
        case ANET_OP_MUL_MAT_ID:
            if (op->type != ANET_TYPE_F32) { // the kernels write an F32 result
                return false;
            }
            if (op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16 || op->src[0]->type == ANET_TYPE_BF16) {
                return op->src[1]->type == ANET_TYPE_F32 && op->src[2]->type == ANET_TYPE_I32 && op->type == ANET_TYPE_F32 &&
                       op->src[0]->nb[0] == anet_type_size(op->src[0]->type) && op->src[1]->nb[0] == sizeof(float) &&
                       op->nb[0] == sizeof(float) && op->src[0]->ne[0] <= INT_MAX - 256 && op->ne[0] <= INT_MAX - 64 &&
                       op->src[1]->ne[1] <= INT_MAX && op->ne[1] <= INT_MAX && op->ne[2] <= INT_MAX - 64;
            }
#ifdef ANET_OPENCL_USE_ADRENO_KERNELS
            if ((anet_prec_get_src(op, 1) == ANET_PREC_BF16 || anet_prec_get_src(op, 1) == ANET_PREC_F32) &&
                use_adreno_moe_kernels(backend_ctx, op->src[0])) {
                return false;
            }
#endif
            if (op->src[0]->type == ANET_TYPE_Q4_0 ||
                op->src[0]->type == ANET_TYPE_Q8_0 ||
                op->src[0]->type == ANET_TYPE_MXFP4 ||
                op->src[0]->type == ANET_TYPE_F16 ||
                op->src[0]->type == ANET_TYPE_BF16) {
                if (op->src[1]->type == ANET_TYPE_F32) {
                    return anet_is_contiguous(op->src[0]) && anet_is_contiguous(op->src[1]);
                }
            }
            // IQ experts: per-slot GEMV (and a tiled prefill GEMM on Adreno) over AoS expert blocks
            if (op->src[0]->type == ANET_TYPE_IQ4_XS  || op->src[0]->type == ANET_TYPE_IQ2_XXS ||
                op->src[0]->type == ANET_TYPE_IQ2_XS  || op->src[0]->type == ANET_TYPE_IQ2_S   ||
                op->src[0]->type == ANET_TYPE_IQ1_M   || op->src[0]->type == ANET_TYPE_IQ3_XXS ||
                op->src[0]->type == ANET_TYPE_IQ3_S) {
#ifndef ANET_OPENCL_USE_ADRENO_KERNELS
                // the 2-3 bit GEMVs read the codebook through the grid images the Adreno IQ
                // GEMV loaders build
                if (op->src[0]->type != ANET_TYPE_IQ4_XS && op->src[0]->type != ANET_TYPE_IQ1_M) {
                    return false;
                }
#endif
                return anet_cl_iq_moe_aos(op->src[0]) &&
                       op->src[1]->type == ANET_TYPE_F32 && op->src[0]->ne[0] % 256 == 0 &&
                       anet_is_contiguous(op->src[0]) && anet_is_contiguous(op->src[1]);
            }
            // q4_0, q8_0 and mxfp4 have general MUL_MAT_ID support,
            // the quantizations here currently do not - they are only supported by Adreno with certain shapes
            if (op->src[0]->type == ANET_TYPE_Q4_1 ||
                op->src[0]->type == ANET_TYPE_Q5_0 ||
                op->src[0]->type == ANET_TYPE_Q5_1 ||
                op->src[0]->type == ANET_TYPE_Q4_K ||
                op->src[0]->type == ANET_TYPE_Q5_K ||
                op->src[0]->type == ANET_TYPE_Q6_K) {
#ifdef ANET_OPENCL_USE_ADRENO_KERNELS
                if (op->src[1]->type == ANET_TYPE_F32) {
                    return use_adreno_moe_kernels(backend_ctx, op->src[0])
                        && anet_is_contiguous(op->src[0])
                        && anet_is_contiguous(op->src[1]);
                }
#endif
                return false;
            }
            return false;
        case ANET_OP_RESHAPE:
        case ANET_OP_VIEW:
        case ANET_OP_PERMUTE:
        case ANET_OP_TRANSPOSE:
            return true;
        case ANET_OP_DIAG:
            return op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_ROPE: {
            const int mode = ((const int32_t *) op->op_params)[2];
            if (!anet_rope_get_truncate(op)) {
                return false;
            }
            // the kernels take src2 == src0 to mean no frequency factors
            if (op->src[2] != nullptr && op->src[2] == op->src[0]) {
                return false;
            }
            const bool is_mrope = mode & ANET_ROPE_TYPE_MROPE;
            const bool is_vision = mode == ANET_ROPE_TYPE_VISION;
            if (is_mrope && !is_vision) {
                if (op->src[0]->type == ANET_TYPE_F32 ||
                    op->src[0]->type == ANET_TYPE_F16) {
                    return true;
                }
                return false;
            }
            if (is_vision) {
                if (op->src[0]->type == ANET_TYPE_F32 ||
                    op->src[0]->type == ANET_TYPE_F16) {
                    return true;
                }
                return false;
            }
            return op->src[0]->type == ANET_TYPE_F32 || op->src[0]->type == ANET_TYPE_F16;
        }
        case ANET_OP_SOLVE_TRI:
            return op->src[0]->type == ANET_TYPE_F32 && anet_is_contiguous(op->src[0]);
        case ANET_OP_IM2COL:
        case ANET_OP_IM2COL_3D:
            return op->type == ANET_TYPE_F16 || op->type == ANET_TYPE_F32;
        case ANET_OP_COL2IM_1D:
            return (op->type == ANET_TYPE_F32 || op->type == ANET_TYPE_F16) &&
                   op->src[0]->type == op->type && anet_is_contiguous(op->src[0]) && anet_is_contiguous(op);
        case ANET_OP_POOL_1D: {
            const int32_t mode = anet_get_op_params_i32(op, 0);
            return op->type == ANET_TYPE_F32 && op->src[0]->type == ANET_TYPE_F32 &&
                   anet_is_contiguous(op->src[0]) && anet_is_contiguous(op) &&
                   // CPU POOL_1D steps through flattened rows using nb[1]. A singleton
                   // dimension can otherwise hide a different row stride from is_contiguous.
                   (anet_nrows(op->src[0]) == 1 ||
                    op->src[0]->nb[1] == anet_row_size(op->src[0]->type, op->src[0]->ne[0])) &&
                   anet_get_op_params_i32(op, 1) > 0 && anet_get_op_params_i32(op, 2) > 0 &&
                   (mode == ANET_OP_POOL_AVG || mode == ANET_OP_POOL_MAX);
        }
        case ANET_OP_POOL_2D: {
            const int32_t mode = anet_get_op_params_i32(op, 0);
            return op->type == ANET_TYPE_F32 && op->src[0]->type == ANET_TYPE_F32 &&
                   anet_is_contiguous(op->src[0]) && anet_is_contiguous(op) &&
                   (mode == ANET_OP_POOL_AVG || mode == ANET_OP_POOL_MAX);
        }
        case ANET_OP_ARGMAX:
            anet_cl_load_kernels_argmax(backend_ctx);
            return op->src[0]->type == ANET_TYPE_F32 && op->type == ANET_TYPE_I32 &&
                   anet_is_contiguous(op->src[0]) && anet_is_contiguous(op) &&
                   backend_ctx->get_kernel_workgroup_size(backend_ctx->argmax.kernel_argmax_f32_i32) >= 64;
        case ANET_OP_LIGHTNING_INDEXER:
            return op->src[0]->type == ANET_TYPE_F32 &&
                   (op->src[1]->type == ANET_TYPE_F32 || op->src[1]->type == ANET_TYPE_F16 || op->src[1]->type == ANET_TYPE_BF16) &&
                   op->src[2]->type == ANET_TYPE_F32 && op->src[3]->type == ANET_TYPE_F16 &&
                   op->src[0]->nb[0] == sizeof(float) && op->src[1]->nb[0] == anet_type_size(op->src[1]->type) &&
                   op->src[2]->nb[0] == sizeof(float) && op->src[3]->nb[0] == sizeof(anet_fp16_t);
        case ANET_OP_TOP_K:
            return op->src[0]->type == ANET_TYPE_F32 && op->type == ANET_TYPE_I32;
        case ANET_OP_TOP_K_MASK:
            return (op->type == ANET_TYPE_F16 || op->type == ANET_TYPE_F32) &&
                op->src[0]->type == op->type &&
                op->src[0]->nb[0] == anet_type_size(op->type) && op->nb[0] == anet_type_size(op->type) &&
                op->src[1]->type == ANET_TYPE_I32 &&
                (!op->src[2] || op->src[2]->type == ANET_TYPE_F32) &&
                (!op->src[3] || op->src[3]->type == ANET_TYPE_I32) &&
                (!op->src[4] || op->src[4]->type == ANET_TYPE_I32);
        case ANET_OP_ARGSORT: {
            anet_cl_load_kernels_argsort(backend_ctx);

            cl_kernel kernel = backend_ctx->argsort.kernel_argsort_f32_i32;
            int max_workgroup_size = backend_ctx->get_kernel_workgroup_size(kernel);

            int cols = 1;
            while (cols < op->ne[0]) {
                cols *= 2;
            }

            return cols <= max_workgroup_size && op->src[0]->type == ANET_TYPE_F32;
        }
        case ANET_OP_SUM_ROWS:
            return op->src[0]->type == ANET_TYPE_F32 && anet_is_contiguous(op->src[0]);
        case ANET_OP_CUMSUM: {
            if (op->src[0]->type != ANET_TYPE_F32 || !anet_is_contiguous(op->src[0])) {
                return false;
            }
            // the two-pass scan covers at most nth*nth elements per row, nth being the largest
            // power of two within the kernel's work-group limit (512 on the Adreno 642L); before
            // the kernels are built, fall back to the device limit
            const int max_wg = backend_ctx->cumsum.kernel_cumsum_blk != nullptr
                ? (int) backend_ctx->get_kernel_workgroup_size(backend_ctx->cumsum.kernel_cumsum_blk)
                : (int) backend_ctx->max_workgroup_size;
            int nth = 1;
            while (2*nth <= max_wg) {
                nth *= 2;
            }
            return op->src[0]->ne[0] <= (int64_t) nth*nth;
        }
        case ANET_OP_DSV4_HC_PRE:
        case ANET_OP_DSV4_HC_POST:
            for (int i = 0; i < (op->op == ANET_OP_DSV4_HC_PRE ? 2 : 4); ++i) {
                if (op->src[i] && op->src[i]->type != ANET_TYPE_F32) {
                    return false;
                }
            }
            return op->type == ANET_TYPE_F32 && anet_is_contiguous(op);
        case ANET_OP_MEAN:
            return op->src[0]->type == ANET_TYPE_F32;
        case ANET_OP_FLASH_ATTN_EXT: {
            // K/V row lists and bias are not supported
            if (op->src[5] != nullptr || anet_flash_attn_ext_has_bias(op)) {
                return false;
            }
#ifdef ANET_OPENCL_USE_ADRENO_KERNELS
            if (use_fa_bin_kernels_prefill(backend_ctx, op->src[0], op->src[1], op->src[2])) {
                return true;
            }
#endif
            // the coopmat FA kernel builds on E17 (850), unlike the generic FA programs below
            if (anet_cl_fa_coopmat_can_use(backend_ctx, op)) {
                return true;
            }
            // Some E17 compilers crash while building FA kernels.
            if (adreno_e17_compiler_quirks(backend_ctx)) {
                return false;
            }

            // The flash_attn programs hold many kernels each and are not split the way the
            // single-purpose programs are. Decline the op where a program may hold only one
            // kernel; attention falls back to the unfused path, which is correct.
            if (backend_ctx->split_kernel_programs) {
                return false;
            }
            const anet_tensor * q = op->src[0];
            const anet_tensor * k = op->src[1];
            const anet_tensor * v = op->src[2];

            const int dk = q->ne[0];
            const int dv = v->ne[0];

            const struct { int dk; int dv; } supported_dims[] = {
                { 40,  40}, { 64,  64}, { 80,  80}, { 96,  96},
                {112, 112}, {128, 128}, {192, 128},
                {192, 192}, {256, 256},
                {512, 512},
            };

            bool dims_supported = false;
            for (size_t i = 0; i < sizeof(supported_dims)/sizeof(supported_dims[0]); ++i) {
                if (supported_dims[i].dk == dk && supported_dims[i].dv == dv) {
                    dims_supported = true;
                    break;
                }
            }
            if (!dims_supported) {
                return false;
            }

            const bool is_f32_f32  = q->type == ANET_TYPE_F32 && k->type == ANET_TYPE_F32 &&
                                     v->type == ANET_TYPE_F32 && op->type == ANET_TYPE_F32;
            const bool is_f16_f16  = q->type == ANET_TYPE_F16 && k->type == ANET_TYPE_F16 &&
                                     v->type == ANET_TYPE_F16 && op->type == ANET_TYPE_F16;
            const bool is_f32_f16  = q->type == ANET_TYPE_F32 && k->type == ANET_TYPE_F16 &&
                                     v->type == ANET_TYPE_F16 && op->type == ANET_TYPE_F32;

            const bool is_f32_q8_0 = q->type == ANET_TYPE_F32 && k->type == ANET_TYPE_Q8_0 &&
                                     v->type == ANET_TYPE_Q8_0 && op->type == ANET_TYPE_F32 &&
                                     dk % 32 == 0 && dv % 32 == 0;
            const bool is_f32_q4_0 = q->type == ANET_TYPE_F32 && k->type == ANET_TYPE_Q4_0 &&
                                     v->type == ANET_TYPE_Q4_0 && op->type == ANET_TYPE_F32 &&
                                     dk % 32 == 0 && dv % 32 == 0;

            // Asymmetric KV: host-dequants both sides to F32, uses f32 kernel.
            auto is_kv_type_ok = [](anet_type t) {
                return t == ANET_TYPE_F16 || t == ANET_TYPE_F32 ||
                       t == ANET_TYPE_Q4_0 || t == ANET_TYPE_Q8_0;
            };
            const bool is_f32_asym = q->type == ANET_TYPE_F32 && op->type == ANET_TYPE_F32 &&
                                     k->type != v->type &&
                                     is_kv_type_ok(k->type) && is_kv_type_ok(v->type);

            const bool kv_combo_ok = is_f32_f32 || is_f16_f16 || is_f32_f16 ||
                                         is_f32_q8_0 || is_f32_q4_0 || is_f32_asym;
            if (!kv_combo_ok) {
                return false;
            }

            if (dk == 512) {
                if (backend_ctx->gpu_family == INTEL) {
                    return false;
                }
                if (!is_f32_f16) {
                    return false;
                }
                if (q->ne[1] == 1) {
                    const char * decode_env = getenv("ANET_OPENCL_FA_DK512_DECODE");
                    const int64_t gqa = k->ne[2] > 0 ? q->ne[2] / k->ne[2] : 0;
                    // GQA 2 and 16 decode on the X2E/A8X MQ kernels (see mq_decode_x2e in anet_cl_flash_attn)
                    const bool gqa_ok = gqa == 4 || gqa == 8 ||
                                        ((backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
                                          backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X) && (gqa == 2 || gqa == 16));
                    if ((decode_env && decode_env[0] == '0') ||
                        backend_ctx->gpu_family != ADRENO || k->ne[2] <= 0 ||
                        !gqa_ok || q->ne[2] % k->ne[2] != 0 ||
                        !anet_opencl_ensure_fa_f32_f16_vec_512(backend_ctx)) {
                        return false;
                    }
                } else {
                    return anet_opencl_supports_fa_prefill_512(backend_ctx, op);
                }
            }
            return true;
        }
        default:
            return false;
    }
}

// Forward declaration - implementation appears later in the file.
static const char * anet_backend_opencl_buffer_type_get_name(anet_backend_buffer_type_t buffer_type);

static anet_guid_t anet_backend_opencl_guid() {
    static anet_guid guid = { 0xde, 0xe0, 0x70, 0xa2, 0x73, 0x4e, 0x4d, 0xbc, 0xb0, 0xc7, 0x4f, 0xd4, 0x6d, 0x4e, 0x90, 0xfe };
    return &guid;
}

static anet_backend_i anet_backend_opencl_i = {
    /* .get_name                = */ anet_backend_opencl_name,
    /* .free                    = */ anet_backend_opencl_free,
    /* .set_tensor_async        = */ NULL,  /* anet_backend_opencl_set_tensor_async */
    /* .get_tensor_async        = */ NULL,  /* anet_backend_opencl_get_tensor_async */
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,  /* anet_backend_opencl_cpy_tensor_async */
    /* .synchronize             = */ anet_backend_opencl_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ anet_backend_opencl_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

anet_backend_t anet_backend_opencl_init(void) {
    anet_backend_dev_t dev = anet_backend_reg_dev_get(anet_backend_opencl_reg(), 0);
    anet_backend_opencl_context *backend_ctx = anet_cl_init(dev);
    backend_ctx->ref_count++;

    anet_backend_t backend = new anet_backend {
        /* .guid    = */ anet_backend_opencl_guid(),
        /* .iface   = */ anet_backend_opencl_i,
        /* .device  = */ dev,
        /* .context = */ backend_ctx
    };

    return backend;
}

bool anet_backend_is_opencl(anet_backend_t backend) {
    return backend && backend->iface.get_name == anet_backend_opencl_name;
}

//
// buffer
//

static void anet_backend_opencl_buffer_free_buffer(anet_backend_buffer_t buffer) {
    anet_backend_opencl_buffer_context * ctx = (anet_backend_opencl_buffer_context *) buffer->context;
    delete ctx;
}

static void * anet_backend_opencl_buffer_get_base(anet_backend_buffer_t buffer) {
    anet_backend_opencl_device_context * dev_ctx = (anet_backend_opencl_device_context *) buffer->buft->device->context;
    return (void *) (uintptr_t) dev_ctx->alignment;
}

static enum anet_status anet_backend_opencl_buffer_init_tensor(anet_backend_buffer_t buffer, anet_tensor * tensor) {
    anet_backend_opencl_buffer_context * ctx = (anet_backend_opencl_buffer_context *) buffer->context;

    if (tensor->view_src != nullptr) {
        ANET_ASSERT(tensor->view_src->buffer->buft == buffer->buft);

        anet_tensor_extra_cl * view_extra = (anet_tensor_extra_cl *) tensor->view_src->extra;
        ANET_ASSERT(view_extra && "view_extra is nullptr?");

        // Reuse extra of the parent tensor. The offset of this view tensor
        // becomes `extra->offset + view_offs` and needs to be calculated when
        // it is used. This changes is needed because of the change to
        // anet_alloc.c in
        // `buffer` passed in here will always be `tensor->buffer`. It is OK
        // to allocate extras from the same buffer context for ordinary
        // intermediate tensors. But for views into kv cache tensors, doing so
        // would mess up the extras used by kv cache.
        // Before #7640, `buffer` is for intermediate tensors, which is always
        // different from that of kv cache tensors.
        //
        // NB: now extra->offset no longer accounts for view_offs.
        // NB: this should not apply to weight tensors (for end-to-end runs, but
        //     may apply for test-backend-ops).
        // FIXME: if any unexpected results are seen, double check the offset -
        // there could be other places that need fix.
        tensor->extra = view_extra;
    } else {
        {
            size_t offset = (char *) tensor->data - (char *) anet_backend_opencl_buffer_get_base(buffer);

            anet_tensor_extra_cl * extra = ctx->anet_opencl_alloc_temp_tensor_extra();
            extra->offset = offset;
            extra->data_device = ctx->buffer[0];
            extra->actual_size = anet_nbytes(tensor);

            tensor->extra = extra;
        }
    }
    return ANET_STATUS_SUCCESS;
}

static void anet_backend_opencl_buffer_clear(anet_backend_buffer_t buffer, uint8_t value) {
    anet_backend_opencl_device_context * dev_ctx = (anet_backend_opencl_device_context *) buffer->buft->device->context;
    anet_backend_opencl_context * backend_ctx = dev_ctx->backend_ctx;

    cl_command_queue queue = backend_ctx->queue;

    anet_backend_opencl_buffer_context * ctx = (anet_backend_opencl_buffer_context *) buffer->context;
    for (cl_mem buf : ctx->buffer) {
        CL_CHECK(clEnqueueFillBuffer(queue, buf, &value, sizeof(value), 0, buffer->size, 0, NULL, NULL));
    }
    CL_CHECK(clFinish(queue));
}

static void anet_backend_opencl_buffer_reset(anet_backend_buffer_t buffer) {
    anet_backend_opencl_buffer_context * ctx = (anet_backend_opencl_buffer_context *) buffer->context;
    ctx->reset();
}

static anet_backend_buffer_i anet_backend_opencl_buffer_interface = {
    /* .free_buffer     = */ anet_backend_opencl_buffer_free_buffer,
    /* .get_base        = */ anet_backend_opencl_buffer_get_base,
    /* .init_tensor     = */ anet_backend_opencl_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ anet_backend_opencl_buffer_set_tensor,
    /* .get_tensor      = */ anet_backend_opencl_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ anet_backend_opencl_buffer_clear,
    /* .reset           = */ anet_backend_opencl_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

//
// buffer type
//

static const char * anet_backend_opencl_buffer_type_get_name(anet_backend_buffer_type_t buffer_type) {
    return "OpenCL";

    ANET_UNUSED(buffer_type);
}

static anet_backend_buffer_t anet_backend_opencl_buffer_type_alloc_buffer(anet_backend_buffer_type_t buffer_type, size_t size) {
    anet_backend_opencl_context *backend_ctx = anet_cl_init(buffer_type->device);
    load_cl_kernels(backend_ctx);

    // clCreateBuffer returns -61 for size 0
    size = std::max(size, (size_t)1);

    cl_int err;
    cl_mem mem = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, size, NULL, &err);
    // On Adreno X1-85 the device pool intermittently fails at hundreds of MB
    // once the heap fragments (e.g. graph-allocator compute-buffer reserve
    // after model load). Four-step retry:
    //   1. normal alloc (fast path)
    //   2. clFinish + retry (drains in-flight allocs)
    //   3. cl_qcom_large_buffer (X2-class driver only, OpenCL 3.0 only)
    //   4. ALLOC_HOST_PTR (host-pinned pool) - last-resort fallback. This
    //      buffer backs compute scratch read/written by every kernel in the
    //      graph, so kernel accesses fall to host memory and runtime perf
    //      degrades meaningfully. Better than failing to load, but the user
    //      should see the warning and consider -ngl reduction.
    if (err != CL_SUCCESS) {
        clFinish(backend_ctx->queue);
        mem = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, size, NULL, &err);
    }
#if ANET_OPENCL_TARGET_VERSION >= 300
    if (err != CL_SUCCESS && backend_ctx->adreno_use_large_buffer && backend_ctx->create_buffer_with_properties) {
        cl_mem_properties props[] = { 0x41A6 /* CL_LARGE_BUFFER_QCOM */, 1, 0 };
        mem = backend_ctx->create_buffer_with_properties(backend_ctx->context, props, CL_MEM_READ_WRITE, size, NULL, &err);
    }
#endif
    if (err != CL_SUCCESS) {
        mem = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, size, NULL, &err);
        if (err == CL_SUCCESS) {
            ANET_LOG_WARN("%s: %.2f MiB allocated via CL_MEM_ALLOC_HOST_PTR fallback - "
                          "device pool exhausted; runtime perf will be degraded. "
                          "Consider lowering -ngl or context size.\n",
                          __func__, size / 1024.0 / 1024.0);
        }
    }

    if (err != CL_SUCCESS) {
        ANET_LOG_ERROR("%s: failed to allocate %.2f MiB (err=%d). "
                       "Consider reducing -ngl, lowering -c / -ub, or using quantized KV cache.\n",
                       __func__, size / 1024.0 / 1024.0, err);
        return nullptr;
    }

    anet_backend_opencl_buffer_context * ctx = new anet_backend_opencl_buffer_context(mem);

    return anet_backend_buffer_init(buffer_type, anet_backend_opencl_buffer_interface, ctx, size);
}

static size_t anet_backend_opencl_buffer_type_get_alignment(anet_backend_buffer_type_t buffer_type) {
    anet_backend_opencl_device_context * dev_ctx = (anet_backend_opencl_device_context *) buffer_type->device->context;
    return dev_ctx->alignment;
}

static size_t anet_backend_opencl_buffer_type_get_max_size(anet_backend_buffer_type_t buffer_type) {
    anet_backend_opencl_device_context * dev_ctx = (anet_backend_opencl_device_context *) buffer_type->device->context;
    return dev_ctx->max_alloc_size;
}

static bool anet_backend_opencl_buffer_type_supports_backend(anet_backend_buffer_type_t buft, anet_backend_t backend) {
    return anet_backend_is_opencl(backend);

    UNUSED(buft);
}

static size_t anet_backend_opencl_buffer_type_get_alloc_size(anet_backend_buffer_type_t buft, const anet_tensor * tensor) {
    size_t size = anet_nbytes(tensor);
#ifdef ANET_OPENCL_SOA_Q
    // set_tensor carves quantized weights into per-component subbuffers (d/q,
    // ql/qh/s/d, ...) whose origins are each rounded up to the device base
    // alignment. When a component's size is not a multiple of the alignment
    // (e.g. q6_K [1536,49155]: size_s = 49155*96 leaves a 96-byte gap at 128-byte
    // alignment), the aligned carve extends past anet_nbytes and the last
    // subbuffer would overlap the next tensor in the pool. Reserve the worst-case
    // carve slack: at most 5 components (q5_K), i.e. 4 aligned gaps.
    if (anet_is_quantized(tensor->type)) {
        anet_backend_opencl_device_context * dev_ctx = (anet_backend_opencl_device_context *) buft->device->context;
        size += 4 * dev_ctx->alignment;
    }
#endif // ANET_OPENCL_SOA_Q
    return size;
}

static anet_backend_buffer_type_i anet_backend_opencl_buffer_type_interface = {
    /* .get_name            = */ anet_backend_opencl_buffer_type_get_name,
    /* .alloc_buffer        = */ anet_backend_opencl_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ anet_backend_opencl_buffer_type_get_alignment,
    /* .get_max_size        = */ anet_backend_opencl_buffer_type_get_max_size,
    /* .get_alloc_size      = */ anet_backend_opencl_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

//
// backend device
//

static const char * anet_backend_opencl_device_get_name(anet_backend_dev_t dev) {
    return "GPUOpenCL";

    ANET_UNUSED(dev);
}

static const char * anet_backend_opencl_device_get_description(anet_backend_dev_t dev) {
    anet_backend_opencl_device_context *dev_ctx = (anet_backend_opencl_device_context *) dev->context;
    return dev_ctx->device_description.c_str();
}

static void anet_backend_opencl_device_get_memory(anet_backend_dev_t dev, size_t * free, size_t * total) {
    anet_backend_opencl_device_context * dev_ctx = (anet_backend_opencl_device_context *) dev->context;

    static const size_t opencl_extra_margin = 1024ull*1024ull*1024ull;

    // OpenCL does not provide reliable currently-free device memory.
    // Use total/global memory as a best-effort upper bound.
    // Improved safety: Reduce by a 1GiB extra margin for common --fit
    *total = dev_ctx->global_mem_size;
    *free  = *total > opencl_extra_margin ? *total - opencl_extra_margin : 0;
}

static enum anet_backend_dev_type anet_backend_opencl_device_get_type(anet_backend_dev_t dev) {
    return ANET_BACKEND_DEVICE_TYPE_GPU;

    ANET_UNUSED(dev);
}

static void anet_backend_opencl_device_get_props(anet_backend_dev_t dev, struct anet_backend_dev_props * props) {
    props->name        = anet_backend_opencl_device_get_name(dev);
    props->description = anet_backend_opencl_device_get_description(dev);
    props->type        = anet_backend_opencl_device_get_type(dev);
    anet_backend_opencl_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = anet_backend_dev_caps {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ false,
        /* .fast_async_host_input = */ false,
    };
}

static anet_backend_t anet_backend_opencl_device_init(anet_backend_dev_t dev, const char * params) {
    anet_backend_opencl_context * backend_ctx = anet_cl_init(dev);
    // Getting a new reference to the backend, increase ref_count
    backend_ctx->ref_count++;

    anet_backend_t backend = new anet_backend {
        /* .guid      = */ anet_backend_opencl_guid(),
        /* .interface = */ anet_backend_opencl_i,
        /* .device    = */ dev,
        /* .context   = */ backend_ctx,
    };

    anet_backend_opencl_device_context * dev_ctx = (anet_backend_opencl_device_context *) dev->context;
    anet_opencl_print_backend_info(dev_ctx);
    return backend;

    ANET_UNUSED(params);
}

static anet_backend_buffer_type_t anet_backend_opencl_device_get_buffer_type(anet_backend_dev_t dev) {
    auto * dev_ctx = static_cast<anet_backend_opencl_device_context *>(dev->context);

    dev_ctx->buffer_type = anet_backend_buffer_type{
        /* .iface   = */ anet_backend_opencl_buffer_type_interface,
        /* .device  = */ dev,
        /* .context = */ nullptr,
    };

    return &dev_ctx->buffer_type;
}

static anet_backend_buffer_t anet_backend_opencl_device_buffer_from_ptr(anet_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    ANET_UNUSED(dev);
    ANET_UNUSED(ptr);
    ANET_UNUSED(size);
    ANET_UNUSED(max_tensor_size);
    return nullptr;
}

static bool anet_backend_opencl_device_supports_op(anet_backend_dev_t dev, const struct anet_tensor * op) {
    anet_cl_init(dev);
    return anet_opencl_supports_op(dev, op);
}

static bool anet_backend_opencl_device_supports_buft(anet_backend_dev_t dev, anet_backend_buffer_type_t buft) {
    // Check 'dev' and 'buffer_type' are not objects belonging to this backend.
    if (dev->iface.get_name != anet_backend_opencl_device_get_name ||
        buft->iface.get_name != anet_backend_opencl_buffer_type_get_name) {
        return false;
    }

    // Check cl_context is the same. clEnqueue* commands may not use
    // buffers from another cl_context.
    anet_backend_opencl_context * backend_ctx0 = anet_cl_init(dev);
    anet_backend_opencl_context * backend_ctx1 = anet_cl_init(buft->device);
    return backend_ctx0->context == backend_ctx1->context;
}

struct anet_backend_device_i anet_backend_opencl_device_i = {
    /* .get_name             = */ anet_backend_opencl_device_get_name,
    /* .get_description      = */ anet_backend_opencl_device_get_description,
    /* .get_memory           = */ anet_backend_opencl_device_get_memory,
    /* .get_type             = */ anet_backend_opencl_device_get_type,
    /* .get_props            = */ anet_backend_opencl_device_get_props,
    /* .init_backend         = */ anet_backend_opencl_device_init,
    /* .get_buffer_type      = */ anet_backend_opencl_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ anet_backend_opencl_device_buffer_from_ptr,
    /* .supports_op          = */ anet_backend_opencl_device_supports_op,
    /* .supports_buft        = */ anet_backend_opencl_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// Backend registry

static const char * anet_backend_opencl_reg_get_name(anet_backend_reg_t reg) {
    return "OpenCL";

    ANET_UNUSED(reg);
}

static size_t anet_backend_opencl_reg_device_count(anet_backend_reg_t reg) {
    return g_anet_backend_opencl_devices.size();

    ANET_UNUSED(reg);
}

static anet_backend_dev_t anet_backend_opencl_reg_device_get(anet_backend_reg_t reg, size_t index) {
    ANET_ASSERT(index < anet_backend_opencl_reg_device_count(reg));

    return &g_anet_backend_opencl_devices[index];

    ANET_UNUSED(reg);
    ANET_UNUSED(index);
}

static struct anet_backend_reg_i anet_backend_opencl_reg_i = {
    /* .get_name         = */ anet_backend_opencl_reg_get_name,
    /* .device_count     = */ anet_backend_opencl_reg_device_count,
    /* .device_get       = */ anet_backend_opencl_reg_device_get,
    /* .get_proc_address = */ NULL,
};

anet_backend_reg_t anet_backend_opencl_reg(void) {
    static std::mutex mutex;
    static anet_backend_reg reg;
    static bool initialized = false;
    std::lock_guard<std::mutex> lock(mutex);

    if (initialized) {
        return &reg;
    }
    initialized = true;

    g_anet_backend_opencl_devices = anet_opencl_probe_devices(&reg);

    reg = anet_backend_reg{
        /* .api_version = */ ANET_BACKEND_API_VERSION,
        /* .iface       = */ anet_backend_opencl_reg_i,
        /* .context     = */ NULL,
    };

    return &reg;
}

ANET_BACKEND_DL_IMPL(anet_backend_opencl_reg)

//------------------------------------------------------------------------------
// Debugging utils
//------------------------------------------------------------------------------
#if 0
#define QK4_0 32
typedef struct {
    anet_fp16_t d;          // delta
    uint8_t qs[QK4_0 / 2];  // nibbles / quants
} block_q4_0;
static_assert(sizeof(block_q4_0) == sizeof(anet_fp16_t) + QK4_0 / 2,
    "wrong q4_0 block size/padding");

#define QK_MXFP4 32

#include <math.h>
#ifdef __cplusplus
#include "half.hpp"
#endif

static void dump_tensor(anet_backend_t backend, const struct anet_tensor * tensor) {
    void * buf = malloc(anet_nbytes(tensor));

    anet_backend_opencl_context *backend_ctx = (anet_backend_opencl_context *)backend->context;
    cl_command_queue queue = backend_ctx->queue;
#ifdef ANET_OPENCL_SOA_Q
    void * buf_q;
    void * buf_d;
#endif

    // Make sure everything is done.
    CL_CHECK(clFinish(queue));

#ifdef ANET_OPENCL_SOA_Q
    if (tensor->type == ANET_TYPE_Q4_0) {
        anet_tensor_extra_cl_q4_0 * extra = (anet_tensor_extra_cl_q4_0 *) tensor->extra;
        ANET_ASSERT(extra);

        size_t size_q = anet_nelements(tensor)/QK4_0 * QK4_0/2;
        size_t size_d = anet_nelements(tensor)/QK4_0 * sizeof(anet_fp16_t);
        ANET_ASSERT(size_q + size_d == anet_nbytes(tensor));
        buf_q = malloc(size_q);
        buf_d = malloc(size_d);

        CL_CHECK(clEnqueueReadBuffer(queue, extra->q, CL_TRUE, 0, size_q, buf_q, 0, NULL, NULL));
        CL_CHECK(clEnqueueReadBuffer(queue, extra->d, CL_TRUE, 0, size_d, buf_d, 0, NULL, NULL));
        CL_CHECK(clFinish(queue));
    } else if (tensor->type == ANET_TYPE_MXFP4) {
        anet_tensor_extra_cl_mxfp4 * extra = (anet_tensor_extra_cl_mxfp4 *) tensor->extra;
        ANET_ASSERT(extra);

        size_t size_q = anet_nelements(tensor)/QK_MXFP4 * QK_MXFP4/2;
        size_t size_e = anet_nelements(tensor)/QK_MXFP4 * sizeof(char);
        ANET_ASSERT(size_q + size_e == anet_nbytes(tensor));
        buf_q = malloc(size_q);
        buf_d = malloc(size_e);

        CL_CHECK(clEnqueueReadBuffer(queue, extra->q, CL_TRUE, 0, size_q, buf_q, 0, NULL, NULL));
        CL_CHECK(clEnqueueReadBuffer(queue, extra->e, CL_TRUE, 0, size_e, buf_d, 0, NULL, NULL));
        CL_CHECK(clFinish(queue));
    } else {
        // Read out the tensor from GPU memory.
        anet_tensor_extra_cl * extra = (anet_tensor_extra_cl *) tensor->extra;
        ANET_ASSERT(extra);

        CL_CHECK(clEnqueueReadBuffer(queue, extra->data_device, CL_TRUE,
        extra->offset, anet_nbytes(tensor), buf, 0, NULL, NULL));
        CL_CHECK(clFinish(queue));
    }
#else
    // Read out the tensor from GPU memory.
    anet_tensor_extra_cl * extra = (anet_tensor_extra_cl *) tensor->extra;
    ANET_ASSERT(extra);

    CL_CHECK(clEnqueueReadBuffer(queue, extra->data_device, CL_TRUE,
        extra->offset, anet_nbytes(tensor), buf, 0, NULL, NULL));
    CL_CHECK(clFinish(queue));
#endif // ANET_OPENCL_SOA_Q

    // Open file and dump.
    char fname[512];
    snprintf(fname, sizeof(fname), "./tensor-dumps/%s.txt", tensor->name);
    FILE * f = fopen(fname, "w");
    if (!f) {
        printf("Failed to open %s\n", fname);
        return;
    }

    if (tensor->type == ANET_TYPE_F32) {
        float * data = (float *) buf;
        for (int i = 0; i < anet_nelements(tensor); ++i) {
            if (isnan(data[i])) {
                printf("NaN found: %s\n", tensor->name);
                break;
            }
            fprintf(f, "%f\n", data[i]);
        }
    } else if (tensor->type == ANET_TYPE_I32) {
        int * data = (int *) buf;
        for (int i = 0; i < anet_nelements(tensor); ++i) {
            if (isnan(data[i])) {
                printf("NaN found: %s\n", tensor->name);
                break;
            }
            fprintf(f, "%d\n", data[i]);
        }
    } else if (tensor->type == ANET_TYPE_F16) {
#ifdef __cplusplus
        half_float::half * data = (half_float::half *) buf;
        for (int i = 0; i < anet_nelements(tensor); ++i) {
            if (std::isnan(data[i])) {
                printf("NaN found: %s\n", tensor->name);
                break;
            }
            fprintf(f, "%f\n", float(data[i]));
        }
#endif
    } else if (tensor->type == ANET_TYPE_Q4_0) {
#ifdef ANET_OPENCL_SOA_Q
        anet_fp16_t * data_d = (anet_fp16_t *)buf_d;
        unsigned char * data_q = (unsigned char *)buf_q;

        for (int i = 0; i < anet_nelements(tensor)/QK4_0; ++i) {
            fprintf(f, "%04x, ", data_d[i]);
            for (int k = 0; k < QK4_0/2; ++k) {
                fprintf(f, "%02x, ", data_q[k]);
            }
            fprintf(f, "\n");
            data_q += QK4_0/2;
        }
        free(buf_d);
        free(buf_q);
#else
        block_q4_0 * data = (block_q4_0 *) buf;
        for (int i = 0; i < anet_nelements(tensor)/QK4_0; ++i) {
            fprintf(f, "%04x, ", data[i].d);
            for (int k = 0; k < QK4_0/2; ++k) {
                fprintf(f, "%02x, ", data[i].qs[k]);
            }
            fprintf(f, "\n");
        }
#endif // ANET_OPENCL_SOA_Q
    }
    free(buf);
    fflush(f);
    fclose(f);
}
#else
#define dump_tensor(tensor)
#endif

//------------------------------------------------------------------------------
// Ops
//------------------------------------------------------------------------------

static bool anet_cl_can_mul_mat(const struct anet_tensor * src0, const struct anet_tensor * src1, struct anet_tensor * dst) {
    const int64_t ne10 = src1->ne[0];

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];

    // TODO: find the optimal values for these
    return (src0->type == ANET_TYPE_F32 || src0->type == ANET_TYPE_F16 || anet_is_quantized(src0->type)) &&
            src1->type == ANET_TYPE_F32 &&
             dst->type == ANET_TYPE_F32 &&
            (ne0 >= 32 && ne1 >= 32 && ne10 >= 32);
}

//------------------------------------------------------------------------------
// Op offloading
//------------------------------------------------------------------------------

typedef void (*anet_cl_func_t)(anet_backend_t backend, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);

static void anet_cl_nop(anet_backend_t backend, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst) {
    ANET_UNUSED(backend);
    ANET_UNUSED(src0);
    ANET_UNUSED(src1);
    ANET_UNUSED(dst);
}

static bool anet_cl_compute_forward(anet_backend_t backend, struct anet_tensor * tensor) {
    anet_cl_func_t func = nullptr;

    anet_tensor * src0 = tensor->src[0];
    anet_tensor * src1 = tensor->src[1];

    const bool any_on_device = tensor->extra
        || (src0 != nullptr && src0->extra)
        || (src1 != nullptr && src1->extra);

    switch (tensor->op) {
        case ANET_OP_GET_ROWS:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_get_rows;
            break;
        case ANET_OP_SET_ROWS:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_set_rows;
            break;
        case ANET_OP_CPY:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_cpy;
            break;
        case ANET_OP_SET:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_set;
            break;
        case ANET_OP_DUP:
        case ANET_OP_CONT:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_dup;
            break;
        case ANET_OP_ADD:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_add;
            break;
        case ANET_OP_ADD_ID:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_add_id;
            break;
        case ANET_OP_MUL:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_mul;
            break;
        case ANET_OP_DIV:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_div;
            break;
        case ANET_OP_SUB:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_sub;
            break;
        case ANET_OP_LOG:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_log;
            break;
        case ANET_OP_SQR:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_sqr;
            break;
        case ANET_OP_SQRT:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_sqrt;
            break;
        case ANET_OP_MEAN:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_mean;
            break;
        case ANET_OP_LEAKY_RELU:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_relu;
            break;
        case ANET_OP_UNARY:
            switch (anet_get_unary_op(tensor)) {
                case ANET_UNARY_OP_GELU:
                    if (!any_on_device) {
                        return false;
                    }
                    func = anet_cl_gelu;
                    break;
                case ANET_UNARY_OP_GELU_ERF:
                    if (!any_on_device) {
                        return false;
                    }
                    func = anet_cl_gelu_erf;
                    break;
                case ANET_UNARY_OP_GELU_QUICK:
                    if (!any_on_device) {
                        return false;
                    }
                    func = anet_cl_gelu_quick;
                    break;
                case ANET_UNARY_OP_SILU:
                    if (!any_on_device) {
                        return false;
                    }
                    func = anet_cl_silu;
                    break;
                case ANET_UNARY_OP_RELU:
                    if (!any_on_device) {
                        return false;
                    }
                    func = anet_cl_relu;
                    break;
                case ANET_UNARY_OP_SIGMOID:
                    if (!any_on_device) {
                        return false;
                    }
                    func = anet_cl_sigmoid;
                    break;
                case ANET_UNARY_OP_TANH:
                    if (!any_on_device) {
                        return false;
                    }
                    func = anet_cl_tanh;
                    break;
                case ANET_UNARY_OP_NEG:
                    if (!any_on_device) {
                        return false;
                    }
                    func = anet_cl_neg;
                    break;
                case ANET_UNARY_OP_EXP:
                    if (!any_on_device) {
                        return false;
                    }
                    func = anet_cl_exp;
                    break;
                case ANET_UNARY_OP_EXPM1:
                    if (!any_on_device) {
                        return false;
                    }
                    func = anet_cl_expm1;
                    break;
                case ANET_UNARY_OP_ABS:
                    if (!any_on_device) {
                        return false;
                    }
                    func = anet_cl_abs;
                    break;
                case ANET_UNARY_OP_SGN:
                    if (!any_on_device) { return false; }
                    func = anet_cl_sgn;
                    break;
                case ANET_UNARY_OP_STEP:
                    if (!any_on_device) { return false; }
                    func = anet_cl_step;
                    break;
                case ANET_UNARY_OP_ELU:
                    if (!any_on_device) { return false; }
                    func = anet_cl_elu;
                    break;
                case ANET_UNARY_OP_XIELU:
                    if (!any_on_device) { return false; }
                    func = anet_cl_xielu;
                    break;
                case ANET_UNARY_OP_HARDSWISH:
                    if (!any_on_device) { return false; }
                    func = anet_cl_hardswish;
                    break;
                case ANET_UNARY_OP_HARDSIGMOID:
                    if (!any_on_device) { return false; }
                    func = anet_cl_hardsigmoid;
                    break;
                case ANET_UNARY_OP_FLOOR:
                    if (!any_on_device) { return false; }
                    func = anet_cl_floor;
                    break;
                case ANET_UNARY_OP_CEIL:
                    if (!any_on_device) { return false; }
                    func = anet_cl_ceil;
                    break;
                case ANET_UNARY_OP_ROUND:
                    if (!any_on_device) { return false; }
                    func = anet_cl_round;
                    break;
                case ANET_UNARY_OP_TRUNC:
                    if (!any_on_device) { return false; }
                    func = anet_cl_trunc;
                    break;
                case ANET_UNARY_OP_SOFTPLUS:
                    if (!any_on_device) {
                        return false;
                    }
                    func = anet_cl_softplus;
                    break;
                default:
                    return false;
            } break;
        case ANET_OP_GLU:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_glu;
            break;
        case ANET_OP_TRI:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_tri;
            break;
        case ANET_OP_FILL:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_fill;
            break;
        case ANET_OP_ARANGE:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_arange;
            break;
        case ANET_OP_CLAMP:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_clamp;
            break;
        case ANET_OP_NORM:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_norm;
            break;
        case ANET_OP_RMS_NORM:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_rms_norm;
            break;
        case ANET_OP_L2_NORM:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_l2_norm;
            break;
        case ANET_OP_GROUP_NORM:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_group_norm;
            break;
        case ANET_OP_REPEAT:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_repeat;
            break;
        case ANET_OP_PAD_REFLECT_1D: {
            const auto * ctx = static_cast<const anet_backend_opencl_context *>(backend->context);
            if (!any_on_device || !ctx->pad.kernel_pad_reflect_1d) {
                return false;
            }
            anet_cl_pad_reflect_1d(backend, tensor->src[0], tensor);
            return true;
        }
        case ANET_OP_PAD:
            if (!any_on_device) {
                return false;
            }
            anet_cl_pad(backend, tensor->src[0], tensor);
            return true;
        case ANET_OP_UPSCALE:
            if (!any_on_device) {
                return false;
            }
            anet_cl_upscale(backend, tensor->src[0], tensor);
            return true;
        case ANET_OP_CONV_2D:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_conv_2d;
            break;
        case ANET_OP_CONV_2D_DW:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_conv2_dw;
            break;
        case ANET_OP_CONV_3D:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_conv_3d;
            break;
        case ANET_OP_SSM_CONV:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_ssm_conv;
            break;
        case ANET_OP_SSM_SCAN:
            if (!any_on_device) {
                return false;
            }
            // SSM_SCAN has 7 source tensors, so it cannot use the standard
            // (src0, src1, dst) func signature. Dispatch directly and return.
            anet_cl_ssm_scan(backend, tensor);
            return true;
        case ANET_OP_GATED_DELTA_NET:
            if (!any_on_device) {
                return false;
            }
            // GDN has 6 source tensors, so it cannot use the standard
            // (src0, src1, dst) func signature. Dispatch directly and return.
            anet_cl_gated_delta_net(backend, tensor);
            return true;
        case ANET_OP_CONCAT:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_concat;
            break;
        case ANET_OP_TIMESTEP_EMBEDDING:
            if (!any_on_device) {
                return false;
            }
            anet_cl_timestep_embedding(backend, tensor->src[0], tensor);
            return true;
        case ANET_OP_MUL_MAT:
            if (!any_on_device && !anet_cl_can_mul_mat(tensor->src[0], tensor->src[1], tensor)) {
                return false;
            }
            func = anet_cl_mul_mat_ext;
            break;
        case ANET_OP_MUL_MAT_ID:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_mul_mat_ext;
            break;
        case ANET_OP_SCALE:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_scale;
            break;
        case ANET_OP_RESHAPE:
        case ANET_OP_VIEW:
        case ANET_OP_PERMUTE:
        case ANET_OP_TRANSPOSE:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_nop;
            break;
        case ANET_OP_DIAG:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_diag;
            break;
        case ANET_OP_SOFT_MAX:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_soft_max;
            break;
        case ANET_OP_ROPE:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_rope;
            break;
        case ANET_OP_SOLVE_TRI:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_solve_tri;
            break;
        case ANET_OP_IM2COL:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_im2col;
            break;
        case ANET_OP_IM2COL_3D:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_im2col_3d;
            break;
        case ANET_OP_COL2IM_1D:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_col2im_1d;
            break;
        case ANET_OP_POOL_1D:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_pool_1d;
            break;
        case ANET_OP_POOL_2D:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_pool_2d;
            break;
        case ANET_OP_ARGMAX:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_argmax;
            break;
        case ANET_OP_LIGHTNING_INDEXER:
            func = anet_cl_lightning_indexer;
            break;
        case ANET_OP_TOP_K:
            func = anet_cl_top_k;
            break;
        case ANET_OP_TOP_K_MASK:
            func = anet_cl_top_k_mask;
            break;
        case ANET_OP_ARGSORT:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_argsort;
            break;
        case ANET_OP_SUM_ROWS:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_sum_rows;
            break;
        case ANET_OP_DSV4_HC_PRE:
        case ANET_OP_DSV4_HC_POST:
            func = anet_cl_dsv4_hc;
            break;
        case ANET_OP_CUMSUM:
            if (!any_on_device) {
                return false;
            }
            func = anet_cl_cumsum;
            break;
        case ANET_OP_FLASH_ATTN_EXT:
            if (!any_on_device) {
                return false;
            }
            anet_cl_flash_attn(backend, tensor->src[0], tensor->src[1], tensor);
            return true;
        default:
            return false;
    }

    func(backend, tensor->src[0], tensor->src[1], tensor);
    return true;
}
