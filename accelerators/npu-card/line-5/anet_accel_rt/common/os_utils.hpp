/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file os_utils.hpp
 * @brief Utilities for OS methods
 **/

#ifndef _ANET_ACCEL_OS_UTILS_HPP_
#define _ANET_ACCEL_OS_UTILS_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "anet_accel/anet_accel_rt_common.hpp"

#include "common/logger_macros.hpp"
#include "common/internal_env_vars.hpp"
#include "common/utils.hpp"

#include <sstream>


namespace anet_accel_rt
{

class AnetAccelRTOSLogger final
{
public:
    static AnetAccelRTOSLogger& get_instance()
    {
        static AnetAccelRTOSLogger instance;
        return instance;
    }

    std::shared_ptr<spdlog::logger> logger()
    {
        return m_anet_accel_rt_os_logger;
    }

private:
    AnetAccelRTOSLogger();
    std::shared_ptr<spdlog::logger> m_anet_accel_rt_os_logger;
};

class CursorAdjustment final
{
public:
    CursorAdjustment();
    ~CursorAdjustment();
private:
#if defined(_WIN32)
    unsigned int m_previous_output_buffer_mode;
#endif /* _WIN32 */
};

#define _ANET_ACCEL_RT_OS_LOG(level, ...)  SPDLOG_LOGGER_CALL(anet_accel_rt::AnetAccelRTOSLogger::get_instance().logger(), level, __VA_ARGS__)
#define ANET_ACCEL_RT_OS_LOG_INFO(...)  _ANET_ACCEL_RT_OS_LOG(spdlog::level::info, __VA_ARGS__)
#define ANET_ACCEL_RT_OS_LOG_WARNNING(...)  _ANET_ACCEL_RT_OS_LOG(spdlog::level::warn, __VA_ARGS__)
#define ANET_ACCEL_RT_OS_LOG_ERROR(...)  _ANET_ACCEL_RT_OS_LOG(spdlog::level::err, __VA_ARGS__)

class OsUtils final
{
public:
    OsUtils() = delete;

    static uint32_t get_curr_pid();
    static uint32_t get_curr_tid();
    static bool is_pid_alive(uint32_t pid);
    static void set_current_thread_name(const std::string &name);
    static anet_accel_status set_current_thread_affinity(uint8_t cpu_index);
    static size_t get_page_size();
    static int set_environment_variable(const std::string &name, const std::string &value);

    static size_t get_dma_able_alignment()
    {
        // Note: Following is a HACK to allow transfers aligned to 512 bytes for specific customers. Although DMA should
        // theoretically work as long as transfers are aligned to descriptor-page-size (512 by default), this
        // configuration is NOT TESTED and may cause unexpected behaviour in many cases.
        static size_t alignment = get_page_size();
        static std::once_flag flag;

        std::call_once(flag, [] () {
            if (auto alignment_str = get_env_variable(ANET_ACCEL_CUSTOM_DMA_ALIGNMENT_ENV_VAR)) {
                std::stringstream ss(alignment_str.release());
                size_t temp_alignment;
                if (!(ss >> temp_alignment)) { // Check 'ss' contains a valid unsigned int.
                    LOGGER__WARNING("Failed to parse custom DMA alignment to size_t");
                    return;
                }
                if (temp_alignment < 64 || !is_powerof2(temp_alignment)) {
                    LOGGER__WARNING("Illegal custom alignment: {}. Must be a power of 2 greater than 64.");
                    return;
                }
                alignment = temp_alignment;
            }
        });

        return alignment;
    }
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_OS_UTILS_HPP_ */
