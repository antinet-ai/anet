/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file monitor_common.hpp
 * @brief Common utilities shared between accelerator and integrated monitors
 **/

#ifndef _ANET_ACCEL_MONITOR_COMMON_HPP_
#define _ANET_ACCEL_MONITOR_COMMON_HPP_

#include "anet_accel/anet_accel_rt.h"

#include <signal.h>

namespace anet_accel_rt
{

class InterruptHandler
{
public:
    static void register_handler();
    static bool is_running() { return m_is_running; }

private:
    static void sigint_handler(int);
    static volatile bool m_is_running;
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_MONITOR_COMMON_HPP_ */
