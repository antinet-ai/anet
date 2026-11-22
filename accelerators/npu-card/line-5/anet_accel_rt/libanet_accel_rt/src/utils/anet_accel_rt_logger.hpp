/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file logger_macros.hpp
 * @brief Declares logger used by anet_accel_rt.
 **/

#ifndef _ANET_ACCEL_RT_LOGGER_HPP_
#define _ANET_ACCEL_RT_LOGGER_HPP_


#include <string.h>
#include <stdint.h>
#include <ctype.h>

#include "anet_accel/anet_accel_rt.h"
#include "common/logger_macros.hpp"
#include "common/utils.hpp"
#include "common/env_vars.hpp"

namespace anet_accel_rt
{

#ifdef _WIN32
#define PATH_SEPARATOR "\\"
#else
#define PATH_SEPARATOR "/"
#endif

#define ANET_ACCEL_RT_SYSLOG_LOGGER_PATTERN ("[%s:%#] [%!] %v") // File logger will print: [source file:line number] [function name] msg (log level and timestamp are built-in the syslog file)

class AnetAccelRTLogger {
public:
#ifdef NDEBUG
    static std::unique_ptr<AnetAccelRTLogger> &get_instance(spdlog::level::level_enum console_level = spdlog::level::warn,
        spdlog::level::level_enum file_level = spdlog::level::info, spdlog::level::level_enum flush_level = spdlog::level::warn)
#else
    static std::unique_ptr<AnetAccelRTLogger> &get_instance(spdlog::level::level_enum console_level = spdlog::level::warn,
        spdlog::level::level_enum file_level = spdlog::level::debug, spdlog::level::level_enum flush_level = spdlog::level::debug)
#endif
    {
        static std::unique_ptr<AnetAccelRTLogger> instance = nullptr;
        auto user_console_logger_level = get_env_variable(ANET_ACCEL_RT_CONSOLE_LOGGER_LEVEL_ENV_VAR);
        if (user_console_logger_level) {
            auto expected_console_level = get_console_logger_level_from_string(user_console_logger_level.value());
            if (expected_console_level) {
                console_level = expected_console_level.release();
            } else {
                LOGGER__WARNING("Failed to parse console logger level from environment variable: {}, status: {}", 
                    user_console_logger_level.value(), expected_console_level.status());
            }
        }
        if (nullptr == instance) {
            instance = make_unique_nothrow<AnetAccelRTLogger>(console_level, file_level, flush_level);
        }
        return instance;
    }

    AnetAccelRTLogger(spdlog::level::level_enum console_level, spdlog::level::level_enum file_level, spdlog::level::level_enum flush_level);
    ~AnetAccelRTLogger() = default;
    AnetAccelRTLogger(AnetAccelRTLogger const&) = delete;
    void operator=(AnetAccelRTLogger const&) = delete;

    static std::string get_log_path(const std::string &path_env_var);
    static std::string get_main_log_path();
    static std::string create_main_log_dir();
    static std::shared_ptr<spdlog::sinks::sink> create_file_sink(const std::string &dir_path, const std::string &filename, bool rotate);
    static Expected<spdlog::level::level_enum> get_console_logger_level_from_string(const std::string &user_console_logger_level)
    {
        static const std::unordered_map<std::string, spdlog::level::level_enum> log_level_map = {
            {"debug", spdlog::level::debug},
            {"info", spdlog::level::info},
            {"warning", spdlog::level::warn},
            {"error", spdlog::level::err},
            {"critical", spdlog::level::critical}
        };
        if(log_level_map.find(user_console_logger_level) != log_level_map.end()) {
            return Expected<spdlog::level::level_enum>(log_level_map.at(user_console_logger_level));
        }
        return make_unexpected(ANET_ACCEL_INVALID_ARGUMENT);
    }

private:
    static std::string parse_log_path(const char *log_path);
    void set_levels(spdlog::level::level_enum console_level, spdlog::level::level_enum file_level, spdlog::level::level_enum flush_level);

    std::shared_ptr<spdlog::sinks::sink> m_console_sink;

    // The main log will written to a centralized directory (home directory)
    // The local log will be written to the local directory or to the path the user has chosen (via $ANET_ACCEL_RT_LOGGER_PATH)
    std::shared_ptr<spdlog::sinks::sink> m_main_log_file_sink;
    std::shared_ptr<spdlog::sinks::sink> m_local_log_file_sink;
    std::shared_ptr<spdlog::sinks::sink> m_syslog_sink;
    std::shared_ptr<spdlog::logger> m_anet_accel_rt_logger;
    bool m_should_print_to_syslog = false;
};


} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_RT_LOGGER_HPP_ */
