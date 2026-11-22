/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file anet_accel_rt_logger.cpp
 * @brief Implements logger used by anet_accel_rt.
 **/

#include "common/utils.hpp"
#include "common/filesystem.hpp"
#include "common/internal_env_vars.hpp"
#include "common/env_vars.hpp"

#include "utils/anet_accel_rt_logger.hpp"

#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/android_sink.h>
#include <spdlog/sinks/null_sink.h>
#ifdef __unix__
#include <pwd.h>
#include <spdlog/sinks/syslog_sink.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <iomanip>
#include <filesystem>
#ifdef _WIN32
#include <AclAPI.h>
#include <shlwapi.h>
#include <shlobj.h>
#endif

namespace fs = std::filesystem;

namespace anet_accel_rt
{

#define MAX_LOG_FILE_SIZE (1024 * 1024) // 1MB

#define ANET_ACCEL_RT_NAME ("AnetAccelRT")
#define ANET_ACCEL_RT_LOGGER_FILENAME ("anet_accel_rt.log")
#define ANET_ACCEL_RT_MAX_NUMBER_OF_LOG_FILES (1) // There will be 2 log files - 1 spare
#ifdef NDEBUG
#define ANET_ACCEL_RT_CONSOLE_LOGGER_PATTERN ("[%n] [%^%l%$] %v") // Console logger will print: [anet_accel_rt] [log level] msg
#else
#define ANET_ACCEL_RT_CONSOLE_LOGGER_PATTERN ("[%Y-%m-%d %X.%e] [%P] [%t] [%n] [%^%l%$] [%s:%#] [%!] %v") // Console logger will print: [timestamp] [PID] [TID] [anet_accel_rt] [log level] [source file:line number] [function name] msg
#endif
#define ANET_ACCEL_RT_MAIN_FILE_LOGGER_PATTERN ("[%Y-%m-%d %X.%e] [%P] [%t] [%n] [%l] [%s:%#] [%!] %v") // File logger will print: [timestamp] [PID] [TID] [anet_accel_rt] [log level] [source file:line number] [function name] msg
#define ANET_ACCEL_RT_LOCAL_FILE_LOGGER_PATTERN ("[%Y-%m-%d %X.%e] [%t] [%n] [%l] [%s:%#] [%!] %v") // File logger will print: [timestamp] [TID] [anet_accel_rt] [log level] [source file:line number] [function name] msg
#define ANET_ACCEL_RT_ANDROID_LOGGER_PATTERN ("%v")               // Android logger will print only message (additional info are built-in)

#define PERIODIC_FLUSH_INTERVAL_IN_SECONDS (5)

#ifdef __unix__
static std::string get_home_directory()
{
    const char *homedir = getenv("HOME");
    if (NULL == homedir) {
        homedir = getpwuid(getuid())->pw_dir;
    }

    return homedir;
}

static bool is_path_accesible(const std::string &path)
{
    auto ret = access(path.c_str(), W_OK);
    if (ret == 0) {
        return true;
    }
    else if (EACCES == errno) {
        return false;
    } else {
        std::cerr << "Failed checking path " << path << " access permissions, errno = " << errno << std::endl;
        return false;
    }
}
#endif /* __unix__ */

#ifdef _WIN32
static bool is_path_accesible(const std::string &path)
{
    // The code is based on examples from: https://cpp.hotexamples.com/examples/-/-/AccessCheck/cpp-accesscheck-function-examples.html
    bool return_val = false;
    SECURITY_INFORMATION security_Info = OWNER_SECURITY_INFORMATION | GROUP_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION | LABEL_SECURITY_INFORMATION;
    PSECURITY_DESCRIPTOR security_desc = NULL;
    DWORD access_mask = GENERIC_WRITE;
    GENERIC_MAPPING mapping = {0xFFFFFFFF};
    mapping.GenericRead = FILE_GENERIC_READ;
    mapping.GenericWrite = FILE_GENERIC_WRITE;
    mapping.GenericExecute = FILE_GENERIC_EXECUTE;
    mapping.GenericAll = FILE_ALL_ACCESS;
    HANDLE h_token = NULL;
    HANDLE h_impersonated_token = NULL;
    PRIVILEGE_SET privilege_set = {0};
    DWORD privilege_set_size = sizeof(privilege_set);
    DWORD granted_access = 0;
    BOOL access_status = FALSE;

    // Retrieves a copy of the security descriptor for the path
    DWORD result = GetNamedSecurityInfo(path.c_str(), SE_FILE_OBJECT, security_Info, NULL, NULL, NULL, NULL, &security_desc);
    if (result != ERROR_SUCCESS) {
        std::cerr << "Failed to get security information for path " << path << " with error = " << result << std::endl;
        return_val = false;
        goto l_exit;
    }

    MapGenericMask(&access_mask, &mapping);
    if (OpenProcessToken(GetCurrentProcess(), TOKEN_ALL_ACCESS, &h_token) == 0) {
        return_val = false;
        std::cerr << "OpenProcessToken() Failed. Cannot check path " << path << " access permissions, last_error = " << GetLastError() << std::endl;
        goto l_release_security_desc;
    }

    // Getting a handle to an impersonation token. It will represent the client that is attempting to gain access.
    if (DuplicateToken(h_token, SecurityImpersonation, &h_impersonated_token) == 0) {
        std::cerr << "DuplicateToken() Failed. Cannot check path " << path << " access permissions, last_error = " << GetLastError() << std::endl;
        return_val = false;
        goto l_close_token;
    }

    if (AccessCheck(security_desc, h_impersonated_token, access_mask, &mapping, &privilege_set, &privilege_set_size, &granted_access, &access_status) == 0) {
        std::cerr << "AccessCheck Failed. Cannot check path " << path << " access permissions, last_error = " << GetLastError() << std::endl;
        return_val = false;
        goto l_close_impersonated_token;
    }

    return_val = (access_status == TRUE);

l_close_impersonated_token:
    if (NULL != h_impersonated_token) {
        (void)CloseHandle(h_impersonated_token);
    }

l_close_token:
    if (NULL != h_token) {
        (void)CloseHandle(h_token);
    }

l_release_security_desc:
    if (NULL != security_desc) {
	    (void)LocalFree(security_desc);
    }
l_exit:
    return return_val;
}
#endif /* _WIN32 */

std::string AnetAccelRTLogger::parse_log_path(const char *log_path)
{
    if ((nullptr == log_path) || (std::strlen(log_path) == 0)) {
        return ".";
    }

    std::string log_path_str(log_path);
    if (log_path_str == "NONE") {
        return "";
    }

    return log_path_str;
}

std::string AnetAccelRTLogger::get_log_path(const std::string &path_env_var)
{
    auto log_path_c_str_exp = get_env_variable(path_env_var.c_str());
    std::string log_path_c_str = (log_path_c_str_exp) ? log_path_c_str_exp.value() : "";
    return parse_log_path(log_path_c_str.c_str());
}


std::string AnetAccelRTLogger::get_main_log_path()
{
#ifdef _WIN32
    // See https://stackoverflow.com/questions/2899013/how-do-i-get-the-application-data-path-in-windows-using-c
    TCHAR local_app_data_path[MAX_PATH];
    auto result = SHGetFolderPath(NULL, CSIDL_LOCAL_APPDATA, NULL, 0, local_app_data_path);
    if (!SUCCEEDED(result)) {
        std::cerr << "Cannot resolve Local Application Data directory path" << std::endl;
        return "";
    }

    const auto anet_accel_dir_path = std::string(local_app_data_path) + PATH_SEPARATOR + "AnetAccel";
    const auto full_path = anet_accel_dir_path + PATH_SEPARATOR + "AnetAccelRT";
#else
    const auto anet_accel_dir_path = get_home_directory() + PATH_SEPARATOR + ".anet_accel";
    const auto full_path = anet_accel_dir_path + PATH_SEPARATOR + "anet_accel_rt";
#endif
    return full_path;
}

std::string AnetAccelRTLogger::create_main_log_dir()
{
    std::string local_log_path = get_log_path(ANET_ACCEL_RT_LOGGER_PATH_ENV_VAR);
    if (local_log_path.length() == 0) {
        return "";
    }

    const auto full_path = get_main_log_path();
    const auto anet_accel_dir_path = fs::path(full_path).parent_path().string();
    auto status = Filesystem::create_directory(anet_accel_dir_path);
    if (ANET_ACCEL_SUCCESS != status) {
        std::cerr << "Cannot create directory at path " << anet_accel_dir_path << std::endl;
        return "";
    }

    status = Filesystem::create_directory(full_path);
    if (ANET_ACCEL_SUCCESS != status) {
        std::cerr << "Cannot create directory at path " << full_path << std::endl;
        return "";
    }

    return full_path;
}

std::shared_ptr<spdlog::sinks::sink> AnetAccelRTLogger::create_file_sink(const std::string &dir_path, const std::string &filename, bool rotate)
{
    if ("" == dir_path) {
        return make_shared_nothrow<spdlog::sinks::null_sink_st>();
    }

    auto is_dir = Filesystem::is_directory(dir_path);
    if (!is_dir) {
        std::cerr << "AnetAccelRT warning: Cannot create log file " << filename << "! Path " << dir_path << " is not valid." << std::endl;
        return make_shared_nothrow<spdlog::sinks::null_sink_st>();
    }
    if (!is_dir.value()) {
        auto status = Filesystem::create_directory(dir_path);
        if (status != ANET_ACCEL_SUCCESS) {
            std::cerr << "AnetAccelRT warning: Cannot create log file " << filename << "! Path " << dir_path << " is not valid." << std::endl;
            return make_shared_nothrow<spdlog::sinks::null_sink_st>();
        }
    }

    if (!is_path_accesible(dir_path)) {
        std::cerr << "AnetAccelRT warning: Cannot create log file " << filename << "! Please check the directory " << dir_path << " write permissions." << std::endl;
        return make_shared_nothrow<spdlog::sinks::null_sink_st>();
    }

    const auto file_path = dir_path + PATH_SEPARATOR + filename;
    if (Filesystem::does_file_exists(file_path) && !is_path_accesible(file_path)) {
        std::cerr << "AnetAccelRT warning: Cannot create log file " << filename << "! Please check the file " << file_path << " write permissions." << std::endl;
        return make_shared_nothrow<spdlog::sinks::null_sink_st>();
    }

    if (rotate) {
        return make_shared_nothrow<spdlog::sinks::rotating_file_sink_mt>(file_path, MAX_LOG_FILE_SIZE, ANET_ACCEL_RT_MAX_NUMBER_OF_LOG_FILES);
    }

    return make_shared_nothrow<spdlog::sinks::basic_file_sink_mt>(file_path);
}

AnetAccelRTLogger::AnetAccelRTLogger(spdlog::level::level_enum console_level, spdlog::level::level_enum file_level, spdlog::level::level_enum flush_level) :
    m_console_sink(make_shared_nothrow<spdlog::sinks::stderr_color_sink_mt>()),
#ifdef __ANDROID__
    m_main_log_file_sink(make_shared_nothrow<spdlog::sinks::android_sink_mt>(ANET_ACCEL_RT_NAME)),
    m_local_log_file_sink(make_shared_nothrow<spdlog::sinks::null_sink_mt>())
#else
    m_main_log_file_sink(create_file_sink(create_main_log_dir(), ANET_ACCEL_RT_LOGGER_FILENAME, true)),
    m_local_log_file_sink(create_file_sink(get_log_path(ANET_ACCEL_RT_LOGGER_PATH_ENV_VAR), ANET_ACCEL_RT_LOGGER_FILENAME, true))
#endif
{
    if ((nullptr == m_console_sink) || (nullptr == m_main_log_file_sink) || (nullptr == m_local_log_file_sink)) {
        std::cerr << "Allocating memory on heap for logger sinks has failed! Please check if this host has enough memory. Writing to log will result in a SEGFAULT!" << std::endl;
        return;
    }

#ifdef __ANDROID__
    m_main_log_file_sink->set_pattern(ANET_ACCEL_RT_ANDROID_LOGGER_PATTERN);
#else
    m_main_log_file_sink->set_pattern(ANET_ACCEL_RT_MAIN_FILE_LOGGER_PATTERN);
    m_local_log_file_sink->set_pattern(ANET_ACCEL_RT_LOCAL_FILE_LOGGER_PATTERN);
#endif

    m_console_sink->set_pattern(ANET_ACCEL_RT_CONSOLE_LOGGER_PATTERN);
    std::vector<std::shared_ptr<spdlog::sinks::sink>> sink_vector = { m_console_sink, m_main_log_file_sink, m_local_log_file_sink };

#ifdef __unix__
    m_should_print_to_syslog = is_env_variable_on(ANET_ACCEL_RT_LOGGER_PRINT_TO_SYSLOG_ENV_VAR, ANET_ACCEL_RT_LOGGER_PRINT_TO_SYSLOG_ENV_VAR_VALUE);
    if (m_should_print_to_syslog) {
        m_syslog_sink = make_shared_nothrow<spdlog::sinks::syslog_sink_mt>("AnetAccelRT", 0, LOG_USER, true);
        m_syslog_sink->set_pattern(ANET_ACCEL_RT_SYSLOG_LOGGER_PATTERN);
        sink_vector.push_back(m_syslog_sink);
    }
#endif

    m_anet_accel_rt_logger = make_shared_nothrow<spdlog::logger>(ANET_ACCEL_RT_NAME, sink_vector.begin(), sink_vector.end());
    if (nullptr == m_anet_accel_rt_logger) {
        std::cerr << "Allocating memory on heap for AnetAccelRT logger has failed! Please check if this host has enough memory. Writing to log will result in a SEGFAULT!" << std::endl;
        return;
    }

    set_levels(console_level, file_level, flush_level);
    spdlog::set_default_logger(m_anet_accel_rt_logger);
}

void AnetAccelRTLogger::set_levels(spdlog::level::level_enum console_level, spdlog::level::level_enum file_level,
    spdlog::level::level_enum flush_level)
{
    m_console_sink->set_level(console_level);
    m_main_log_file_sink->set_level(file_level);
    m_local_log_file_sink->set_level(file_level);
    if (m_should_print_to_syslog) {
        auto is_env_var_set = get_env_variable(ANET_ACCEL_RT_SYSLOG_LOGGER_LEVEL_ENV_VAR);
        if (is_env_var_set) {
            auto syslog_level = AnetAccelRTLogger::get_console_logger_level_from_string(is_env_var_set.value());
            if (syslog_level) {
                m_syslog_sink->set_level(syslog_level.value());
            }
        } else {
            m_syslog_sink->set_level(file_level);
        }
    }

    if (is_env_variable_on(ANET_ACCEL_RT_LOGGER_FLUSH_EVERY_PRINT_ENV_VAR)) {
        m_anet_accel_rt_logger->flush_on(spdlog::level::trace);
        std::cerr << "AnetAccelRT warning: Flushing log file on every print. May reduce AnetAccelRT performance!" << std::endl;
    } else {
        m_anet_accel_rt_logger->flush_on(flush_level);
    }

    // Setting loggr level to min active level, as traces will only show if the sink level is set to their level
    m_anet_accel_rt_logger->set_level(static_cast<spdlog::level::level_enum>(SPDLOG_ACTIVE_LEVEL));

#ifdef __unix__
    // We block certain signals in the flush thread so that a sigwait thread (if present) will be the one receiving them.
    SigwaitThreadCreationContext sigwait_thread_creation_context;
#endif
    spdlog::flush_every(std::chrono::seconds(PERIODIC_FLUSH_INTERVAL_IN_SECONDS));
}

} /* namespace anet_accel_rt */
