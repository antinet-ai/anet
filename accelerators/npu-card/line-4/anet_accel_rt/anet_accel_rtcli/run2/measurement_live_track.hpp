/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file measurement_live_track.hpp
 * @brief Device measurements live track
 **/

#ifndef _ANET_ACCEL_ANET_ACCEL_RTCLI_RUN2_MEASUREMENT_LIVE_TRACK_HPP_
#define _ANET_ACCEL_ANET_ACCEL_RTCLI_RUN2_MEASUREMENT_LIVE_TRACK_HPP_

#include "anet_accel/anet_accel_rt.h"

#include "common/device_measurements.hpp"
#include "live_stats.hpp"

#include <nlohmann/json.hpp>

class MeasurementLiveTrack : public LiveStats::Track
{
public:
    static anet_accel_rt::Expected<std::shared_ptr<MeasurementLiveTrack>> create_shared(anet_accel_rt::Device &vdevice, bool measure_power,
        bool measure_current, bool measure_temp);

    virtual ~MeasurementLiveTrack() = default;
    virtual anet_accel_status start_impl() override;
    virtual uint32_t push_text_impl(std::stringstream &ss) override;
    virtual void push_json_impl(nlohmann::ordered_json &json) override;

    MeasurementLiveTrack(std::shared_ptr<PowerMeasurement> power_measurement, std::shared_ptr<PowerMeasurement> current_measurement,
        std::shared_ptr<TemperatureMeasurement> temp_measurement, const std::string &device_id);

private:
    void push_json_measurment_val(nlohmann::ordered_json &device_json, std::shared_ptr<BaseMeasurement> measurment, const std::string &measurment_name);
    std::shared_ptr<PowerMeasurement> m_power_measurement;
    std::shared_ptr<PowerMeasurement> m_current_measurement;
    std::shared_ptr<TemperatureMeasurement> m_temp_measurement;

    std::string m_device_id;
};

#endif /* _ANET_ACCEL_ANET_ACCEL_RTCLI_RUN2_MEASUREMENT_LIVE_TRACK_HPP_ */
