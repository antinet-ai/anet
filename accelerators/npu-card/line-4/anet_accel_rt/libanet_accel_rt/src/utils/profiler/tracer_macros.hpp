/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file tracer_macros.hpp
 * @brief Macros for tracing mechanism for AnetAccelRT + FW events
 **/

#ifndef _ANET_ACCEL_TRACER_MACROS_HPP_
#define _ANET_ACCEL_TRACER_MACROS_HPP_

#include "tracer.hpp"

namespace anet_accel_rt
{

#define TRACE(type, ...) (Tracer::trace<type>(__VA_ARGS__))

}

#endif // _ANET_ACCEL_TRACER_MACROS_HPP_