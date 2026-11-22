/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file anet_accel_monitor.cpp
 * @brief AnetAccel monitor that detects device type and dispatches to the appropriate monitor
 **/

#include "anet_accel_monitor.hpp"
#include "integrated_monitor.hpp"
#include "accelerator_monitor.hpp"

namespace anet_accel_rt
{

bool AnetAccelMonitor::is_integrated()
{
    auto device = Device::create();
    if (ANET_ACCEL_SUCCESS != device.status()) {
        return false;
    }

    auto type = device.value()->get_type();
    return (Device::Type::INTEGRATED == type);
}

anet_accel_status AnetAccelMonitor::run(bool verbose)
{
    if (is_integrated()) {
        return IntegratedMonitor::run(verbose);
    }

    return AcceleratorMonitor::run();
}

} /* namespace anet_accel_rt */
