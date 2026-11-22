/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file anet_accel_rt_perfetto.cpp
 * @brief Implementation of the anet_accel_rt perfetto macros
 **/

#include "anet_accel_rt_perfetto.hpp"


ANET_ACCEL_PERFETTO_INITIALIZER(anet_accel_rt_perfetto,
    ANET_ACCEL_RT_LIBRARY_TRACK,
    PIPELINE_TRACK,
    ASYNC_INFER_TRACK,
    SCHEDULER_TRACK);
