/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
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
    static size_t get_dma_able_alignment();
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_OS_UTILS_HPP_ */
