/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file power_measurement_command.hpp
 * @brief Measure power of AnetAccel chip
 **/

#ifndef _ANET_ACCEL_POWER_MEASUREMENT_COMMAND_HPP_
#define _ANET_ACCEL_POWER_MEASUREMENT_COMMAND_HPP_

#include "anet_accel_rtcli.hpp"
#include "command.hpp"
#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/device.hpp"
#include "CLI/CLI.hpp"

class LongPowerMeasurement final {
public:
    LongPowerMeasurement(Device &device, anet_accel_power_measurement_types_t measurement_type);
    ~LongPowerMeasurement() = default;
    anet_accel_status stop();

    const anet_accel_power_measurement_data_t &data() const
    {
        return m_data;
    }

    const std::string &power_units() const
    {
        return m_power_units;
    }

private:
    Device &m_device;
    anet_accel_power_measurement_types_t m_measurement_type;
    anet_accel_power_measurement_data_t m_data;
    std::string m_power_units;
};

class PowerMeasurementSubcommand final : public DeviceCommand {
public:
    explicit PowerMeasurementSubcommand(CLI::App &parent_app);

    static Expected<LongPowerMeasurement> start_power_measurement(Device &device,
        anet_accel_dvm_options_t dvm, anet_accel_power_measurement_types_t measurement_type,
        uint32_t sampling_period, uint32_t averaging_factor);
    static void init_sampling_period_option(CLI::Option *sampling_period);
    static void init_averaging_factor_option(CLI::Option *averaging_factor);
    static anet_accel_sampling_period_t get_sampling_period(uint32_t sampling_period);
    static anet_accel_averaging_factor_t get_averaging_factor(uint32_t averaging_factor);
    static const char *get_power_units(anet_accel_power_measurement_types_t measurement_type);

protected:
    anet_accel_status execute_on_device(Device &device) override;

private:
    struct power_measurement_params {
        anet_accel_dvm_options_t dvm_option;
        anet_accel_power_measurement_types_t measurement_type;
        uint32_t sampling_period;
        uint32_t averaging_factor;
    };

    power_measurement_params m_params;
    uint32_t m_power_measurement_duration;

    static void init_dvm_option(CLI::Option *dvm_option);
    static void init_measurement_type_option(CLI::Option *measurement_type);
    anet_accel_status run_long_power_measurement(Device &device);
    anet_accel_status run_single_power_measurement(Device &device);
};

#endif /* _ANET_ACCEL_POWER_MEASUREMENT_COMMAND_HPP_ */
