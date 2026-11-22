/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file tracker_core.hpp
 * @brief Core tracker logic
 **/

#ifndef _ANET_ACCELTRACKER_SRC_TRACKER_CORE_HPP_
#define _ANET_ACCELTRACKER_SRC_TRACKER_CORE_HPP_

#include "tracklet.hpp"
#include "association.hpp"
#include "kalman_filter.hpp"
#include "anet_acceltracker.h"
#include "expected.hpp"

#include <vector>
#include <memory>
#include <mutex>

namespace anet_acceltracker {

class Tracker {
public:
    static anet_accelpp::Expected<std::unique_ptr<Tracker>> create(const anet_accel_tracker_config_t &config);
    ~Tracker() = default;

    anet_accelpp::Expected<anet_accelpp_status> predict();
    std::vector<anet_accel_tracklet_t> &get_current_tracklets();
    anet_accelpp::Expected<anet_accelpp_status> update(const anet_accel_detections_t *detections);

private:
    explicit Tracker(const anet_accel_tracker_config_t &config);

    anet_accel_tracker_config_t m_config;
    uint32_t m_next_id;
    Association m_association;
    KalmanFilter m_kf;
    std::vector<Tracklet> m_tracklets;
    std::vector<anet_accel_tracklet_t> m_output_tracklets;
    mutable std::mutex m_mutex;
};

} // namespace anet_acceltracker

#endif // _ANET_ACCELTRACKER_SRC_TRACKER_CORE_HPP_
