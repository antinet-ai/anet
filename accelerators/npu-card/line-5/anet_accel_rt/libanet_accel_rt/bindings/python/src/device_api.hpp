/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file device_api.hpp
 * @brief Defines binding to anet_accel device
 *
 **/

#ifndef _DEVICE_API_HPP_
#define _DEVICE_API_HPP_

#include "anet_accel/anet_accel_rt.h"
#include <anet_accel/platform.h>
#include "anet_accel/device.hpp"

#include "utils.hpp"
#include "hef_api.hpp"
#include "network_group_api.hpp"

#include <pybind11/pybind11.h>


namespace anet_accel_rt
{


class PowerMeasurementData
{ 
public:
    float32_t m_average_value;
    float32_t m_average_time_value_milliseconds;
    float32_t m_min_value;
    float32_t m_max_value;
    uint32_t m_total_number_of_samples;
    PowerMeasurementData(anet_accel_power_measurement_data_t &&c_power_data);
    bool equals(const PowerMeasurementData &other);
    static py::tuple get_state(const PowerMeasurementData &power_measurement_data);
    static PowerMeasurementData set_state(py::tuple t);
    const static uint32_t NUM_OF_MEMBERS = 5;
};


class DeviceWrapper;
using DeviceWrapperPtr = std::shared_ptr<DeviceWrapper>;

class DeviceWrapper final
{
public:

    static std::vector<std::string> scan();
    static DeviceWrapperPtr create(const std::string &device_id);
    static DeviceWrapperPtr create_pcie(anet_accel_pcie_device_info_t &device_info);
    void release();

    DeviceWrapper(std::unique_ptr<Device> &&device) : m_device(std::move(device))
#ifdef ANET_ACCEL_IS_FORK_SUPPORTED
    , m_atfork_guard(this, {
        .before_fork = [this]() { if (m_device) m_device->before_fork(); },
        .after_fork_in_parent = [this]() { if (m_device) m_device->after_fork_in_parent(); },
        .after_fork_in_child = [this]() { if (m_device) m_device->after_fork_in_child(); },
    })
#endif
    {}

    Device& device()
    {
        VALIDATE_NOT_NULL(m_device, ANET_ACCEL_INTERNAL_FAILURE);
        return *(m_device.get());
    }

    const Device& device() const
    {
        VALIDATE_NOT_NULL(m_device, ANET_ACCEL_INTERNAL_FAILURE);
        return *(m_device.get());
    }

    bool is_valid()
    {
        return (nullptr != m_device);
    }

    Device& operator*() // Used for control_internals
    {
        return device();
    }

    /* Controls */
    anet_accel_device_identity_t identify();
    anet_accel_core_information_t core_identify();
    void set_fw_logger(anet_accel_fw_logger_level_t level, uint32_t interface_mask);
    void set_throttling_state(bool should_activate);
    bool get_throttling_state();
    void set_overcurrent_state(bool should_activate);
    bool get_overcurrent_state();
    py::bytes read_memory(uint32_t address, uint32_t length);
    void write_memory(uint32_t address, py::bytes data, uint32_t length);
    void test_chip_memories();
    void i2c_write(anet_accel_i2c_slave_config_t *slave_config, uint32_t register_address, py::bytes data,
        uint32_t length);
    py::bytes i2c_read(anet_accel_i2c_slave_config_t *slave_config, uint32_t register_address, uint32_t length);
    float32_t power_measurement(anet_accel_dvm_options_t dvm,
        anet_accel_power_measurement_types_t measurement_type);
    void start_power_measurement(anet_accel_averaging_factor_t averaging_factor, anet_accel_sampling_period_t sampling_period);
    void set_power_measurement(anet_accel_measurement_buffer_index_t buffer_index, anet_accel_dvm_options_t dvm,
        anet_accel_power_measurement_types_t measurement_type);
    PowerMeasurementData get_power_measurement(anet_accel_measurement_buffer_index_t buffer_index, bool should_clear);
    void stop_power_measurement();
    void reset(anet_accel_reset_device_mode_t mode);
    py::bytes read_board_config();
    void write_board_config(py::bytes data);
    anet_accel_extended_device_information_t get_extended_device_information();
    anet_accel_health_info_t get_health_information();
    void set_pause_frames(bool rx_pause_frames_enable);
    void wd_enable(anet_accel_cpu_id_t cpu_id);
    void wd_disable(anet_accel_cpu_id_t cpu_id);
    void wd_config(anet_accel_cpu_id_t cpu_id, uint32_t wd_cycles, anet_accel_watchdog_mode_t wd_mode);
    uint32_t previous_system_state(anet_accel_cpu_id_t cpu_id);
    anet_accel_chip_temperature_info_t get_chip_temperature();
    anet_accel_performance_stats_t query_performance_stats(uint32_t sampling_period_ms);
    uint32_t get_current_limit();
    std::vector<uint32_t> get_supported_clock_frequencies(anet_accel_clock_domain_t domain);
    void set_nominal_clock_frequency(anet_accel_clock_domain_t domain, uint32_t frequency_mhz);
    uint32_t get_default_nominal_clock_frequency(anet_accel_clock_domain_t domain);
    uint32_t get_nominal_clock_frequency(anet_accel_clock_domain_t domain);
    uint32_t get_current_clock_frequency(anet_accel_clock_domain_t domain);
    void set_notification_callback(const std::function<void(uintptr_t, const anet_accel_notification_t&, py::object)> &callback,
        anet_accel_notification_id_t notification_id, py::object opaque);
    void remove_notification_callback(anet_accel_notification_id_t notification_id);
    const char *get_dev_id() const;
    void set_sleep_state(anet_accel_sleep_state_t sleep_state);

    static void bind(py::module &m);

private:
    std::unique_ptr<Device> m_device;
#ifdef ANET_ACCEL_IS_FORK_SUPPORTED
    AtForkRegistry::AtForkGuard m_atfork_guard;
#endif
};

} /* namespace anet_accel_rt */

#endif /* _DEVICE_API_HPP_ */
