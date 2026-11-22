/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file association.hpp
 * @brief Data association algorithms
 **/

#ifndef _ANET_ACCELTRACKER_SRC_ASSOCIATION_HPP_
#define _ANET_ACCELTRACKER_SRC_ASSOCIATION_HPP_

#include "anet_acceltracker.h"
#include "tracklet.hpp"
#include "expected.hpp"

#include <vector>

namespace anet_acceltracker {

float32_t compute_iou(const anet_accel_detection_t &det1, const anet_accel_detection_t &det2);

struct AssociationConfig {
    float32_t iou_threshold;
    float32_t iou_weight;
    bool is_class_aware;
    uint32_t max_tracklets;

    explicit AssociationConfig(const anet_accel_tracker_config_t &cfg);
};

struct AssociationResult {
    std::vector<std::pair<const anet_accel_detection_t*, Tracklet*>> matches;
    std::vector<const anet_accel_detection_t*> unmatched_detections;
    std::vector<Tracklet*> unmatched_tracklets;
};

class Association {
public:
    explicit Association(const AssociationConfig &config);
    ~Association() = default;

    anet_accelpp::Expected<anet_accelpp_status> run(const anet_accel_detections_t *detections, std::vector<Tracklet> &tracklets);

    const AssociationResult &result() const { return m_result; }

private:
    AssociationConfig m_config;
    AssociationResult m_result;
    std::vector<bool> m_matched_trks;
};

} // namespace anet_acceltracker

#endif // _ANET_ACCELTRACKER_SRC_ASSOCIATION_HPP_
