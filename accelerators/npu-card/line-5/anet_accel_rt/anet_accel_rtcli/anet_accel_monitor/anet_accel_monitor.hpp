/**
 * @file anet_accel_monitor.hpp
 * @brief AnetAccel monitor that detects device type and dispatches to the appropriate monitor
 **/

#ifndef _ANET_ACCEL_ANET_ACCEL_MONITOR_HPP_
#define _ANET_ACCEL_ANET_ACCEL_MONITOR_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/device.hpp"

#include <vector>
#include <memory>

namespace anet_accel_rt
{

class AnetAccelMonitor
{
public:
    static anet_accel_status run(bool verbose);

private:
    static bool is_integrated();
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_ANET_ACCEL_MONITOR_HPP_ */
