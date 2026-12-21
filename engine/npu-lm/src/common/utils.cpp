/// \file utils.cpp
/// \brief utils class
/// \author AnetNpuLm Team
/// \date 2025-06-24
/// \version 0.9.24
/// 
/// \note This file contains some utility functions for the AnetNpuLm project.
#include "utils/utils.hpp"
#include <filesystem>
#include <cstdlib>
#include <mutex>

#ifdef _WIN32
#include <windows.h>
#include <shlobj.h>
#else
#include <unistd.h>
#include <limits.h>
#endif

namespace utils {

std::string find_model_list() {
    std::string install_prefix = CMAKE_INSTALL_PREFIX;

    // 1. Check ANET_NPU_LM_CONFIG_PATH environment variable
    const char* env_path = std::getenv("ANET_NPU_LM_CONFIG_PATH");
    if (env_path && *env_path) {
        if (std::filesystem::exists(env_path)) {
            std::cerr << "[ANET_NPU_LM]  Using custom model list path: " << env_path << std::endl;
            return env_path;
        }
    }

    // Portable development-tree location (next to the executable, then CWD).
    std::string exe_dir = get_executable_directory();
    std::string exe_relative_path = exe_dir + "/model_list.json";
    if (std::filesystem::exists(exe_relative_path)) {
        return exe_relative_path;
    }
    if (std::filesystem::exists("model_list.json")) {
        return "model_list.json";
    }

    // Relocatable installed bundle, independent of its original prefix.
    std::string bundle_path = exe_dir + "/../share/anet_npu_lm/model_list.json";
    if (std::filesystem::exists(bundle_path)) {
        return bundle_path;
    }

    // Legacy configured prefix.
    std::string installed_path = install_prefix + "/share/anet_npu_lm/model_list.json";
    if (std::filesystem::exists(installed_path)) {
        return installed_path;
    }

    // If not found, throw an error
    throw std::runtime_error("model_list.json not found. Please set ANET_NPU_LM_CONFIG_PATH or place it next to the executable.");
}

std::string find_model_info() {
    std::string install_prefix = CMAKE_INSTALL_PREFIX;

    // 1. Check ANET_NPU_LM_MODELINFO_PATH environment variable
    const char* env_path = std::getenv("ANET_NPU_LM_MODELINFO_PATH");
    if (env_path && *env_path) {
        if (std::filesystem::exists(env_path)) {
            std::cerr << "[ANET_NPU_LM]  Using custom model info path: " << env_path << std::endl;
            return env_path;
        }
    }

    // 2. Stay next to an explicitly configured model_list.json. A relocated
    // install points ANET_NPU_LM_CONFIG_PATH at its own share/anet_npu_lm; without this the
    // lookup falls through to the baked-in prefix below and we end up sizing
    // and hash-checking downloads against a different (stale) revision.
    const char* config_path = std::getenv("ANET_NPU_LM_CONFIG_PATH");
    if (config_path && *config_path) {
        std::filesystem::path sibling =
            std::filesystem::path(config_path).parent_path() / "model_info.json";
        if (std::filesystem::exists(sibling)) {
            return sibling.string();
        }
    }

#ifndef _WIN32
    // Linux: Portable
    // if (std::filesystem::exists("model_list.json")) {
    //     return "model_list.json";
    // }
    std::string exe_dir = get_executable_directory();
    std::string exe_relative_path = exe_dir + "/model_info.json";
    if (std::filesystem::exists(exe_relative_path)) {
        return exe_relative_path;
    }

    // Relocatable installed bundle, independent of its original prefix.
    std::string bundle_path = exe_dir + "/../share/anet_npu_lm/model_info.json";
    if (std::filesystem::exists(bundle_path)) {
        return bundle_path;
    }

    // Linux: install
    std::string installed_path = install_prefix + "/share/anet_npu_lm/model_info.json";
    if (std::filesystem::exists(installed_path)) {
        return installed_path;
    }
#else
    // Windows: Check relative to executable
    std::string exe_dir = get_executable_directory();
    std::string exe_relative_path = exe_dir + "\\model_info.json";
    if (std::filesystem::exists(exe_relative_path)) {
        return exe_relative_path;
    }
#endif

    // If not found, throw an error
    throw std::runtime_error("model_info.json not found. Please set ANET_NPU_LM_MODELINFO_PATH or place it next to the executable.");
}

namespace {
std::mutex g_xclbin_override_mutex;
std::string g_xclbin_path_override;
} // namespace

void set_xclbin_path_override(const std::string& path) {
    if (path.empty()) {
        throw std::invalid_argument("xclbin path override must not be empty");
    }
    std::lock_guard<std::mutex> lock(g_xclbin_override_mutex);
    g_xclbin_path_override = path;
}

std::string find_xclbin_path() {
    {
        std::lock_guard<std::mutex> lock(g_xclbin_override_mutex);
        if (!g_xclbin_path_override.empty()) {
            if (!std::filesystem::exists(g_xclbin_path_override + "/xclbins")) {
                throw std::runtime_error("configured xclbins directory not found: " +
                                         g_xclbin_path_override + "/xclbins");
            }
            return g_xclbin_path_override;
        }
    }

    std::string xclbin_prefix = CMAKE_XCLBIN_PREFIX;

    // Check ANET_NPU_LM_CONFIG_PATH environment variable
    const char* env_path = std::getenv("ANET_NPU_LM_XCLBIN_PATH");
    if (env_path && *env_path) {
        // Remove possible "/xclbins" or "/xclbins/" from the end of the path
        std::string path(env_path);
        if (path.size() > 9 && path.substr(path.size() - 9) == "/xclbins/") {
            path = path.substr(0, path.size() - 9);
        } else if (path.size() > 9 && path.substr(path.size() - 9) == "\\xclbins\\") {
            path = path.substr(0, path.size() - 9);
        } else if (path.size() > 8 && path.substr(path.size() - 8) == "/xclbins") {
            path = path.substr(0, path.size() - 8);
        } else if (path.size() > 8 && path.substr(path.size() - 8) == "\\xclbins") {
            path = path.substr(0, path.size() - 8);
        }

        if (std::filesystem::exists(path + "/xclbins")) {
            return path;
        }
    }

    // Portable development-tree location (next to the executable, then CWD).
    std::string exe_dir = get_executable_directory();
    if (std::filesystem::exists(exe_dir + "/xclbins")) {
        return exe_dir;
    }
    if (std::filesystem::exists("xclbins")) {
        return ".";
    }

    // Relocatable installed bundle. The caller appends /xclbins.
    std::string bundle_path = exe_dir + "/../share/anet_npu_lm";
    if (std::filesystem::exists(bundle_path + "/xclbins")) {
        return bundle_path;
    }

    // Legacy configured prefix.
    std::string installed_path = xclbin_prefix;
    if (std::filesystem::exists(installed_path + "/xclbins")) {
        return installed_path;
    }

    // If not found, throw an error
    throw std::runtime_error("xclbins not found. Please set ANET_NPU_LM_XCLBIN_PATH or place it next to the executable.");
}

std::string get_executable_directory() {
#ifdef _WIN32
    char buffer[MAX_PATH];
    GetModuleFileNameA(NULL, buffer, MAX_PATH);
    std::string exe_path(buffer);
    size_t last_slash = exe_path.find_last_of("\\");
    if (last_slash != std::string::npos) {
        return exe_path.substr(0, last_slash);
    }
    return ".";
#else
    char buffer[PATH_MAX] = {0};
    ssize_t len = readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
    if (len > 0) {
        buffer[len] = '\0';
        std::string exe_path(buffer);
        size_t last_slash = exe_path.find_last_of("/");
        if (last_slash != std::string::npos) {
            return exe_path.substr(0, last_slash);
        }
    }
    return ".";
#endif
}

std::string get_user_directory() {
#ifdef _WIN32
    char buffer[MAX_PATH];
    if (SUCCEEDED(SHGetFolderPathA(NULL, CSIDL_PROFILE, NULL, 0, buffer))) {
        return std::string(buffer);
    }
    // Fallback to current directory if user folder cannot be found
    return ".";
#else
    const char* home = std::getenv("HOME");
    if (home && *home) {
        return std::string(home) + "/.config";
    }
    return ".";
#endif
}

///@brief get_server_port gets the server port from environment variable ANET_NPU_LM_SERVE_PORT
///@return the server port, default is 52625 if environment variable is not set
int get_server_port(int user_port) {
    if (user_port > 0 && user_port <= 65535) {
        return user_port;
    }
    else {
#ifdef _WIN32
        char* port_env = nullptr;
        size_t len = 0;
        if (_dupenv_s(&port_env, &len, "ANET_NPU_LM_SERVE_PORT") == 0 && port_env != nullptr) {
            try {
                int port = std::stoi(port_env);
                free(port_env);
                if (port > 0 && port <= 65535) {
                    return port;
                }
            }
            catch (const std::exception&) {
                free(port_env);
                // Invalid port number, use default
            }
        }
#else
        const char* port_env = std::getenv("ANET_NPU_LM_SERVE_PORT");
        if (port_env && *port_env) {
            try {
                int port = std::stoi(port_env);
                if (port > 0 && port <= 65535) {
                    return port;
                }
            }
            catch (const std::exception&) {
                // Invalid port number, use default
            }
        }
#endif
    }

    return 52625; // Default port
}

///@brief get_models_directory gets the models directory from environment variable or defaults to user/.anet_npu_lm/models on Windows or ~/.config/anet_npu_lm on Linux
///@return the models directory path
std::string get_models_directory() {
#ifdef _WIN32
    char* model_path_env = nullptr;
    size_t len = 0;
    if (_dupenv_s(&model_path_env, &len, "ANET_NPU_LM_MODEL_PATH") == 0 && model_path_env != nullptr) {
        std::string custom_path(model_path_env);
        free(model_path_env);
        if (!custom_path.empty()) {
            return custom_path;
        }
    }
#else
    const char* model_path_env = std::getenv("ANET_NPU_LM_MODEL_PATH");
    if (model_path_env && *model_path_env) {
        return std::string(model_path_env);
    }
#endif
    // Fallback to user/.anet_npu_lm/ on Windows or ~/.config/anet_npu_lm on Linux if environment variable is not set
    std::string user_dir = get_user_directory();
#ifdef _WIN32
    return user_dir + "\\.anet_npu_lm";
#else
    return user_dir + "/anet_npu_lm";
#endif
}

} // end of namespace utils
