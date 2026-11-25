#pragma once

#include <array>
#include <cstddef>
#include <string>
#if defined(_WIN32)
#include "common/trtUtils.h"
#else
#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>
#endif

namespace anet_edge_llm
{
namespace test
{

//! The plugin and test executables use separate lib and bin/unitTests folders,
//! so a path derived from /proc/self/exe looks in the wrong place.
//! ANET_EDGE_LLM_PLUGIN_PATH is the linker's own answer, passed down by
//! unittests/CMakeLists.txt. The executable-relative form stays as the fallback
//! for a binary run outside that build.
inline std::string const& pluginLibraryPath()
{
    static std::string const path = [] {
#if defined(ANET_EDGE_LLM_PLUGIN_PATH)
        return std::string{ANET_EDGE_LLM_PLUGIN_PATH};
#elif defined(_WIN32)
        return std::string{kDEFAULT_ANET_EDGE_LLM_PLUGIN_PATH};
#else
        std::array<char, PATH_MAX> executablePath{};
        ssize_t const size = readlink("/proc/self/exe", executablePath.data(), executablePath.size() - 1);
        if (size <= 0)
        {
            return std::string{"./libNvInfer_anet_edge_llm_plugin.so"};
        }

        std::string const executable(executablePath.data(), static_cast<size_t>(size));
        size_t const separator = executable.find_last_of('/');
        if (separator == std::string::npos)
        {
            return std::string{"./libNvInfer_anet_edge_llm_plugin.so"};
        }
        return executable.substr(0, separator + 1) + "libNvInfer_anet_edge_llm_plugin.so";
#endif
    }();
    return path;
}

//! Platform text for the most recent failed load, captured at load time because the thread's error state does not
//! survive later calls.
inline std::string& pluginLoadErrorStorage()
{
    static std::string error;
    return error;
}

//! TensorRT retains registered plugin creators for the process lifetime, and the
//! plugin owns the AllReduce path registry, so the library must stay mapped after
//! the first test that opens it. RTLD_GLOBAL lets dlsym(RTLD_DEFAULT, ...) in the
//! runtime resolve the plugin's C-ABI registration symbols; Windows records the
//! module handle for the same lookup.
inline void* loadPluginLibrary() noexcept
{
    static void* const handle = [] {
#if defined(_WIN32)
        void* const module = openDynamicLibrary(pluginLibraryPath().c_str());
        if (module == nullptr)
        {
            pluginLoadErrorStorage() = "Windows error " + std::to_string(GetLastError());
        }
        // getLoadedAnetEdgeLlmPluginSymbol() finds the loaded plugin module by its file name.
        return module;
#else
        void* const module = dlopen(pluginLibraryPath().c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (module == nullptr)
        {
            char const* const error = dlerror();
            pluginLoadErrorStorage() = error != nullptr ? error : "";
        }
        return module;
#endif
    }();
    return handle;
}

inline std::string const& pluginLoadError()
{
    loadPluginLibrary();
    return pluginLoadErrorStorage();
}

} // namespace test
} // namespace anet_edge_llm
