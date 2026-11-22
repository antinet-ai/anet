/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file anet_acceltracker.cpp
 * @brief C API Implementation
 **/

#include "anet_acceltracker.h"
#include "tracker_core.hpp"
#include "utils.hpp"

#include <cstring>
#include <memory>
#include <new>

struct Tracker {
    std::unique_ptr<anet_acceltracker::Tracker> impl;
};

extern "C" {

ANET_ACCELPPAPI anet_accelpp_status anet_accel_tracker_create(const anet_accel_tracker_config_t *config, anet_accel_tracker *tracker)
{
    CHECK_NOT_NULL(config);
    CHECK_NOT_NULL(tracker);

    auto expected_impl = anet_acceltracker::Tracker::create(*config);
    CHECK_EXPECTED_AS_STATUS(expected_impl);

    auto ctx = new (std::nothrow) ::Tracker();
    CHECK_NOT_NULL(ctx);
    ctx->impl = std::move(expected_impl.value());

    *tracker = ctx;
    return ANET_ACCELPP_SUCCESS;
}

ANET_ACCELPPAPI anet_accelpp_status anet_accel_tracker_release(anet_accel_tracker tracker)
{
    CHECK_NOT_NULL(tracker);

    delete tracker;
    return ANET_ACCELPP_SUCCESS;
}

ANET_ACCELPPAPI anet_accelpp_status anet_accel_tracker_update(anet_accel_tracker tracker, const anet_accel_detections_t *detections)
{
    CHECK_NOT_NULL(tracker);
    CHECK_NOT_NULL(tracker->impl);
    CHECK_NOT_NULL(detections);

    auto status = tracker->impl->update(detections);
    CHECK_EXPECTED_AS_STATUS(status);
    return ANET_ACCELPP_SUCCESS;
}

ANET_ACCELPPAPI anet_accelpp_status anet_accel_tracker_predict(anet_accel_tracker tracker, anet_accel_tracklets_t *tracklets)
{
    CHECK_NOT_NULL(tracker);
    CHECK_NOT_NULL(tracklets);
    CHECK_NOT_NULL(tracker->impl);

    auto predict_status = tracker->impl->predict();
    CHECK_EXPECTED_AS_STATUS(predict_status);

    auto &results = tracker->impl->get_current_tracklets();
    tracklets->tracklets = results.data();
    tracklets->count = results.size();
    return ANET_ACCELPP_SUCCESS;
}

}
