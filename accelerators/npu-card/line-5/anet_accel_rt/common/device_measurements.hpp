/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file device_measurements.hpp
 * @brief Measure temperature, power and current of AnetAccel chip
 **/

#ifndef _ANET_ACCEL_DEVICE_MEASUREMENTS_HPP_
#define _ANET_ACCEL_DEVICE_MEASUREMENTS_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/device.hpp"

#include "common/runtime_statistics_internal.hpp"

#include <thread>
#include <mutex>
#include <atomic>


enum class ShouldMeasurePower {
    AUTO_DETECT, // auto detect if should measure power, based on device.get_capabilities()
    NO,
    YES
};

class BaseMeasurement
{
public:
    BaseMeasurement(anet_accel_rt::Device &device, anet_accel_status &status);
    virtual ~BaseMeasurement();

    virtual anet_accel_status start_measurement() = 0;
    void stop_measurement();
    anet_accel_rt::AccumulatorResults get_data();
    anet_accel_rt::AccumulatorResults get_interval_data_and_reset();

    virtual std::string measurement_unit() = 0;

protected:
    anet_accel_rt::Device &m_device;
    std::thread m_thread;
    std::atomic_bool m_is_thread_running;
    std::mutex m_mutex;
    anet_accel_rt::AccumulatorPtr m_acc;
    anet_accel_rt::AccumulatorPtr m_interval_acc;

private:
    virtual anet_accel_status sanity_check() = 0;
};


class TemperatureMeasurement : public BaseMeasurement
{
public:
    static anet_accel_rt::Expected<std::shared_ptr<TemperatureMeasurement>> create_shared(anet_accel_rt::Device &device);

    virtual ~TemperatureMeasurement() = default;

    virtual anet_accel_status start_measurement() override;

    virtual std::string measurement_unit() override
    {
        return "C";
    }

    TemperatureMeasurement(anet_accel_rt::Device &device, anet_accel_status &status);

private:
    virtual anet_accel_status sanity_check() override;
};


class PowerMeasurement : public BaseMeasurement
{
public:
    static anet_accel_rt::Expected<std::shared_ptr<PowerMeasurement>> create_shared(anet_accel_rt::Device &device,
        anet_accel_power_measurement_types_t measurement_type);
    virtual ~PowerMeasurement() = default;

    virtual anet_accel_status start_measurement() override;

    virtual std::string measurement_unit() override
    {
        switch (m_measurement_type) {
        case ANET_ACCEL_POWER_MEASUREMENT_TYPES__SHUNT_VOLTAGE:
        case ANET_ACCEL_POWER_MEASUREMENT_TYPES__BUS_VOLTAGE:
            return "mV";
        case ANET_ACCEL_POWER_MEASUREMENT_TYPES__AUTO:
        case ANET_ACCEL_POWER_MEASUREMENT_TYPES__POWER:
            return "W";
        case ANET_ACCEL_POWER_MEASUREMENT_TYPES__CURRENT:
            return "mA";
        default:
            return "Nan";
        };
    }

    PowerMeasurement(anet_accel_rt::Device &device, anet_accel_power_measurement_types_t measurement_type,
        anet_accel_status &status);

private:
    anet_accel_power_measurement_types_t m_measurement_type;
    virtual anet_accel_status sanity_check() override;
};

#endif /* _ANET_ACCEL_DEVICE_MEASUREMENTS_HPP_ */
