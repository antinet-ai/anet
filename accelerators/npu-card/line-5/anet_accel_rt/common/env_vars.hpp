/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file env_vars.hpp
 * @brief: defines a set of environment variables used in the AnetAccelRT
 * **/

#ifndef ANET_ACCEL_ENV_VARS_HPP_
#define ANET_ACCEL_ENV_VARS_HPP_


namespace anet_accel_rt
{

#define ANET_ACCEL_RT_LOGGER_PATH_ENV_VAR ("ANET_ACCEL_RT_LOGGER_PATH")

#define ANET_ACCEL_RT_CONSOLE_LOGGER_LEVEL_ENV_VAR ("ANET_ACCEL_RT_CONSOLE_LOGGER_LEVEL")

#define SCHEDULER_MON_ENV_VAR ("ANET_ACCEL_MONITOR")
#define SCHEDULER_MON_TIME_INTERVAL_IN_MILLISECONDS_ENV_VAR ("ANET_ACCEL_MONITOR_TIME_INTERVAL")

#define TRACE_ENV_VAR ("ANET_ACCEL_TRACE")
#define TRACE_ENV_VAR_VALUE ("scheduler")
#define TRACE_ENV_VAR_TIME_IN_SECONDS_BOUNDED_DUMP ("ANET_ACCEL_TRACE_TIME_IN_SECONDS_BOUNDED_DUMP")
#define TRACE_ENV_VAR_SIZE_IN_KB_BOUNDED_DUMP ("ANET_ACCEL_TRACE_SIZE_IN_KB_BOUNDED_DUMP")

#define PERFETTO_TRACE_ENV_VAR ("ANET_ACCEL_PERFETTO_TRACE")

#define PROFILER_FILE_ENV_VAR ("ANET_ACCEL_TRACE_PATH")

} /* namespace anet_accel_rt */

#endif /* ANET_ACCEL_ENV_VARS_HPP_ */