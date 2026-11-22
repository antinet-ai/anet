/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file control_soc.hpp
 * @brief Contains defines and declarations related to controlling AnetAccel SOC
 **/

#ifndef _ANET_ACCEL_CONTROL_SOC_HPP_
#define _ANET_ACCEL_CONTROL_SOC_HPP_

#include "common/utils.hpp"
#include "anet_accel/expected.hpp"
#include "anet_accel/anet_accel_rt.h"
#include <atomic>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <thread>
#include <condition_variable>

namespace anet_accel_rt
{

template <typename T>
static Expected<T> read_number_from_file(const std::string &path)
{
    std::ifstream f(path);
    CHECK(f.is_open(), ANET_ACCEL_OPEN_FILE_FAILURE, "Failed to open file: {}", path);
    T number;
    f >> number;
    CHECK(!f.fail(), ANET_ACCEL_FILE_OPERATION_FAILURE, "Failed to read number from file: {}", path);
    return number;
};

class SocPowerMeasurement final
{
public:
    SocPowerMeasurement(anet_accel_power_measurement_types_t type = ANET_ACCEL_POWER_MEASUREMENT_TYPES__MAX_ENUM)
        : m_averaging_factor(ANET_ACCEL_AVERAGE_FACTOR_MAX_ENUM), m_dvm(ANET_ACCEL_DVM_OPTIONS_MAX_ENUM), m_data({}),
          m_type(type), m_sampling_period(ANET_ACCEL_SAMPLING_PERIOD_MAX_ENUM), m_is_running(false),
          m_average_factor_value(0), m_sampling_interval_microseconds(0), m_sampling_period_value(0)
    {
    }
    ~SocPowerMeasurement();

    anet_accel_power_measurement_data_t get_data();
    void                           set_data(const anet_accel_power_measurement_data_t &new_data);
    void                           clear_data();
    void                           monitor();
    anet_accel_status                   start();
    anet_accel_status                   stop();
    anet_accel_status config(anet_accel_averaging_factor_t averaging_factor, anet_accel_sampling_period_t sampling_period);
    static Expected<float32_t> measure(anet_accel_dvm_options_t dvm, anet_accel_power_measurement_types_t measurement_type);

private:
    anet_accel_averaging_factor_t m_averaging_factor;
    anet_accel_dvm_options_t m_dvm;
    anet_accel_power_measurement_data_t m_data;
    anet_accel_power_measurement_types_t m_type;
    anet_accel_sampling_period_t m_sampling_period;
    std::atomic<bool> m_is_running;
    std::mutex m_data_mutex;
    std::mutex m_is_running_mutex;
    std::condition_variable m_is_running_cv;
    std::thread m_power_monitoring_thread;
    uint32_t m_average_factor_value;
    uint32_t m_sampling_interval_microseconds;
    uint32_t m_sampling_period_value;
};

class ControlSoc final
{
public:
    ControlSoc() = delete;
    static Expected<anet_accel_chip_temperature_info_t> get_chip_temperature();
};

} // namespace anet_accel_rt

#endif /* _ANET_ACCEL_CONTROL_SOC_HPP_ */
