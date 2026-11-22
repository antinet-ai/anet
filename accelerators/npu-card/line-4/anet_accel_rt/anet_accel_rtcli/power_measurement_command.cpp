/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file power_measurement_command.cpp
 * @brief Measure power of AnetAccel chip
 **/

#include "power_measurement_command.hpp"
#include <thread>


PowerMeasurementSubcommand::PowerMeasurementSubcommand(CLI::App &parent_app) :
    DeviceCommand(parent_app.add_subcommand("measure-power", "Measures power consumption")), m_params(),
    m_power_measurement_duration(0)
{
    m_app->add_option("--duration", m_power_measurement_duration, "The duration in seconds to measure power consumption")
        ->check(CLI::Validator(CLI::PositiveNumber));

    CLI::Option *sampling_period = m_app->add_option("--sampling-period", m_params.sampling_period, "Sampling Period")
        ->needs("--duration");
    CLI::Option *averaging_factor = m_app->add_option("--averaging-factor", m_params.averaging_factor, "Averaging Factor")
        ->needs("--duration");
    init_dvm_option(m_app->add_option("--dvm", m_params.dvm_option,
                "DVM type. \n\
Which DVM will be measured. Default (AUTO) will be different according to the board: \n\
Default (AUTO) for EVB is an approximation to the total power consumption of the chip in PCIe setups. \n\
It sums VDD_CORE, MIPI_AVDD and AVDD_H. Only POWER can be measured with this option. \n\
Default (AUTO) for platforms supporting current monitoring (such as M.2 and mPCIe): OVERCURRENT_PROTECTION"));
    init_measurement_type_option(m_app->add_option("--type", m_params.measurement_type, "Power Measurement type"));
    init_sampling_period_option(sampling_period);
    init_averaging_factor_option(averaging_factor);
}

void PowerMeasurementSubcommand::init_dvm_option(CLI::Option *dvm_option)
{
    dvm_option->transform(AnetAccelCheckedTransformer<anet_accel_dvm_options_t>({
            { "AUTO", ANET_ACCEL_DVM_OPTIONS_AUTO },
            { "VDD_CORE", ANET_ACCEL_DVM_OPTIONS_VDD_CORE },
            { "VDD_IO", ANET_ACCEL_DVM_OPTIONS_VDD_IO },
            { "MIPI_AVDD", ANET_ACCEL_DVM_OPTIONS_MIPI_AVDD },
            { "MIPI_AVDD_H", ANET_ACCEL_DVM_OPTIONS_MIPI_AVDD_H },
            { "USB_AVDD_IO", ANET_ACCEL_DVM_OPTIONS_USB_AVDD_IO },
            { "VDD_TOP", ANET_ACCEL_DVM_OPTIONS_VDD_TOP },
            { "USB_AVDD_IO_HV", ANET_ACCEL_DVM_OPTIONS_USB_AVDD_IO_HV },
            { "AVDD_H", ANET_ACCEL_DVM_OPTIONS_AVDD_H },
            { "SDIO_VDD_IO", ANET_ACCEL_DVM_OPTIONS_SDIO_VDD_IO },
            { "OVERCURRENT_PROTECTION", ANET_ACCEL_DVM_OPTIONS_OVERCURRENT_PROTECTION }
        }))
        ->default_val("AUTO");
}

void PowerMeasurementSubcommand::init_measurement_type_option(CLI::Option *measurement_type)
{
    measurement_type->transform(AnetAccelCheckedTransformer<anet_accel_power_measurement_types_t>({
            { "AUTO", ANET_ACCEL_POWER_MEASUREMENT_TYPES__AUTO },
            { "SHUNT_VOLTAGE", ANET_ACCEL_POWER_MEASUREMENT_TYPES__SHUNT_VOLTAGE },
            { "BUS_VOLTAGE", ANET_ACCEL_POWER_MEASUREMENT_TYPES__BUS_VOLTAGE },
            { "POWER", ANET_ACCEL_POWER_MEASUREMENT_TYPES__POWER },
            { "CURRENT", ANET_ACCEL_POWER_MEASUREMENT_TYPES__CURRENT }
        }))
        ->default_val("AUTO");
}

void PowerMeasurementSubcommand::init_sampling_period_option(CLI::Option *sampling_period)
{
    sampling_period->default_val(1100)
        ->transform(CLI::IsMember({140, 204, 332, 588, 1100, 2116, 4156, 8244}));
}

void PowerMeasurementSubcommand::init_averaging_factor_option(CLI::Option *averaging_factor)
{
    averaging_factor->default_val(256)
        ->transform(CLI::IsMember({1, 4, 16, 64, 128, 256, 512, 1024}));
}

anet_accel_status PowerMeasurementSubcommand::execute_on_device(Device &device)
{
    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;

    if (0 < m_power_measurement_duration) {
        status = run_long_power_measurement(device);
    } else {
        status = run_single_power_measurement(device);
    }

    if (ANET_ACCEL_SUCCESS != status) {
        std::cerr << "Failed power measurement, status " << status << std::endl;
        return status;
    }

    return ANET_ACCEL_SUCCESS;
}

Expected<LongPowerMeasurement> PowerMeasurementSubcommand::start_power_measurement(Device &device,
    anet_accel_dvm_options_t dvm, anet_accel_power_measurement_types_t measurement_type, uint32_t sampling_period,
    uint32_t averaging_factor)
{
    anet_accel_sampling_period_t sampling_period_enum = get_sampling_period(
        sampling_period);
    if (ANET_ACCEL_SAMPLING_PERIOD_MAX_ENUM == sampling_period_enum) {
        std::cerr << "Failed to parse sampling period: " << sampling_period << std::endl;
        return make_unexpected(ANET_ACCEL_NOT_FOUND);
    }

    anet_accel_averaging_factor_t averaging_factor_enum = get_averaging_factor(
        averaging_factor);
    if (ANET_ACCEL_AVERAGE_FACTOR_MAX_ENUM == averaging_factor_enum) {
        std::cerr << "Failed to parse averaging factor: " << averaging_factor << std::endl;
        return make_unexpected(ANET_ACCEL_NOT_FOUND);
    }

    anet_accel_status status = device.stop_power_measurement();
    if (ANET_ACCEL_SUCCESS != status) {
        std::cerr << "Failed initial power measurement stop, status " << status << std::endl;
        return make_unexpected(status);
    }

    status = device.set_power_measurement(ANET_ACCEL_MEASUREMENT_BUFFER_INDEX_0, dvm, measurement_type);
    if (ANET_ACCEL_SUCCESS != status) {
        std::cerr << "Failed to set power measurement parameters, status " << status << std::endl;
        return make_unexpected(status);
    }

    status = device.start_power_measurement(averaging_factor_enum, sampling_period_enum);
    if (ANET_ACCEL_SUCCESS != status) {
        std::cerr << "Failed to start power measurement, status " << status << std::endl;
        return make_unexpected(status);
    }

    return LongPowerMeasurement(device, measurement_type);
}

LongPowerMeasurement::LongPowerMeasurement(Device &device,
    anet_accel_power_measurement_types_t measurement_type) : m_device(device),
    m_measurement_type(measurement_type), m_data(), m_power_units()
{}

anet_accel_status LongPowerMeasurement::stop()
{
    anet_accel_status status = m_device.stop_power_measurement();
    if (ANET_ACCEL_SUCCESS != status) {
        std::cerr << "Failed to stop power measurement, status " << status << std::endl;
        return status;
    }

    TRY(m_data, m_device.get_power_measurement(ANET_ACCEL_MEASUREMENT_BUFFER_INDEX_0, true));

    const char *power_units = PowerMeasurementSubcommand::get_power_units(m_measurement_type);
    if (nullptr == power_units) {
        std::cerr << "Failed to get power measurement units of type " << m_measurement_type << std::endl;
        return ANET_ACCEL_NOT_FOUND;
    }
    m_power_units = power_units;

    return ANET_ACCEL_SUCCESS;
}

anet_accel_sampling_period_t PowerMeasurementSubcommand::get_sampling_period(uint32_t sampling_period)
{
    switch (sampling_period) {
    case 140:
        return ANET_ACCEL_SAMPLING_PERIOD_140US;
    case 204:
        return ANET_ACCEL_SAMPLING_PERIOD_204US;
    case 332:
        return ANET_ACCEL_SAMPLING_PERIOD_332US;
    case 588:
        return ANET_ACCEL_SAMPLING_PERIOD_588US;
    case 1100:
        return ANET_ACCEL_SAMPLING_PERIOD_1100US;
    case 2116:
        return ANET_ACCEL_SAMPLING_PERIOD_2116US;
    case 4156:
        return ANET_ACCEL_SAMPLING_PERIOD_4156US;
    case 8244:
        return ANET_ACCEL_SAMPLING_PERIOD_8244US;
    default:
        return ANET_ACCEL_SAMPLING_PERIOD_MAX_ENUM;
    }
}

anet_accel_averaging_factor_t PowerMeasurementSubcommand::get_averaging_factor(uint32_t averaging_factor)
{
    switch (averaging_factor) {
    case 1:
        return ANET_ACCEL_AVERAGE_FACTOR_1;
    case 4:
        return ANET_ACCEL_AVERAGE_FACTOR_4;
    case 16:
        return ANET_ACCEL_AVERAGE_FACTOR_16;
    case 64:
        return ANET_ACCEL_AVERAGE_FACTOR_64;
    case 128:
        return ANET_ACCEL_AVERAGE_FACTOR_128;
    case 256:
        return ANET_ACCEL_AVERAGE_FACTOR_256;
    case 512:
        return ANET_ACCEL_AVERAGE_FACTOR_512;
    case 1024:
        return ANET_ACCEL_AVERAGE_FACTOR_1024;
    default:
        return ANET_ACCEL_AVERAGE_FACTOR_MAX_ENUM;
    }
}

anet_accel_status PowerMeasurementSubcommand::run_long_power_measurement(Device &device)
{
    auto long_power_measurement = start_power_measurement(device, m_params.dvm_option,
        m_params.measurement_type, m_params.sampling_period, m_params.averaging_factor);
    if (!long_power_measurement) {
        return long_power_measurement.status();
    }

    std::this_thread::sleep_for(std::chrono::seconds(m_power_measurement_duration));

    anet_accel_status status = long_power_measurement.value().stop();
    if (ANET_ACCEL_SUCCESS != status) {
        return status;
    }

    const anet_accel_power_measurement_data_t &measurement_data = long_power_measurement.value().data();
    const std::string &power_units = long_power_measurement.value().power_units();

    std::cout << "Measuring power consumption over " << m_power_measurement_duration << " seconds:" << std::endl;
    std::cout << "Total samples: " << measurement_data.total_number_of_samples << std::endl;
    std::cout << "Max value (" << power_units << "): " << measurement_data.max_value << std::endl;
    std::cout << "Min value (" << power_units << "): " << measurement_data.min_value << std::endl;
    std::cout << "Average value (" << power_units << "): " << measurement_data.average_value << std::endl;
    std::cout << "Average time per sample (ms): " << measurement_data.average_time_value_milliseconds << std::endl;
    return ANET_ACCEL_SUCCESS;
}

const char *PowerMeasurementSubcommand::get_power_units(anet_accel_power_measurement_types_t measurement_type)
{
    switch (measurement_type) {
    case ANET_ACCEL_POWER_MEASUREMENT_TYPES__SHUNT_VOLTAGE:
    case ANET_ACCEL_POWER_MEASUREMENT_TYPES__BUS_VOLTAGE:
        return "mV";
    case ANET_ACCEL_POWER_MEASUREMENT_TYPES__AUTO:
    case ANET_ACCEL_POWER_MEASUREMENT_TYPES__POWER:
        return "W";
    case ANET_ACCEL_POWER_MEASUREMENT_TYPES__CURRENT:
        return "mA";
    default:
        return nullptr;
    };
}

anet_accel_status PowerMeasurementSubcommand::run_single_power_measurement(Device &device)
{
    TRY(auto measurement, device.power_measurement(m_params.dvm_option, m_params.measurement_type));

    const char *power_units = get_power_units(m_params.measurement_type);
    if (nullptr == power_units) {
        std::cerr << "Failed to get power measurement units of type " << m_params.measurement_type << std::endl;
        return ANET_ACCEL_NOT_FOUND;
    }

    std::cout << "Current power consumption (" << power_units << "): " << measurement << std::endl;
    return ANET_ACCEL_SUCCESS;
}
