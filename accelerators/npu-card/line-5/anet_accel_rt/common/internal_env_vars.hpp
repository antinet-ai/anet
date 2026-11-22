/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file internal_env_Vars.hpp
 * @brief: defines a set of internal environment variables used for development
 * **/

#ifndef ANET_ACCEL_INTERNAL_ENV_VARS_HPP_
#define ANET_ACCEL_INTERNAL_ENV_VARS_HPP_


namespace anet_accel_rt
{

/* hrpc-server, communication */

/* Forces AnetAccel session based on socket to use a specific device. This env var should be set to the iface name (i.e eth0) */
#define ANET_ACCEL_SOCKET_BIND_TO_INTERFACE_ENV_VAR ("ANET_ACCEL_SOCKET_BIND_TO_INTERFACE")

/* Overrides hRPC requests timeout. value in seconds */
#define ANET_ACCEL_REQUEST_TIMEOUT_SECONDS ("ANET_ACCEL_REQUEST_TIMEOUT_SECONDS")

/* General */

/* Corresponds to CacheManager::update_cache_offset(check_snapshots, require_changes) */
#define ANET_ACCEL_RT_CHECK_CACHE_UPDATE_ENV_VAR ("ANET_ACCEL_RT_CHECK_CACHE_UPDATE")
#define ANET_ACCEL_RT_REQUIRE_CACHE_CHANGES_ENV_VAR ("ANET_ACCEL_RT_REQUIRE_CACHE_CHANGES")

/* Controls the number of descriptor lists in cache MultiSgEdgeLayer (set for double buffering) */
#define ANET_ACCEL_CACHE_DESC_LISTS_COUNT_ENV_VAR ("ANET_ACCEL_CACHE_DESC_LISTS_COUNT")

/* Used for the internal CLI mode `measure-nnc-performance` */
#define ANET_ACCEL_CONFIGURE_FOR_HW_INFER_ENV_VAR ("ANET_ACCEL_CONFIGURE_FOR_HW_INFER")

/* Disable context switch intermediate buffer reuse (naive plan) */
#define ANET_ACCEL_FORCE_NAIVE_PER_BUFFER_TYPE_ALOCATION_ENV_VAR ("ANET_ACCEL_FORCE_NAIVE_PER_BUFFER_TYPE_ALOCATION")

/* forces the minimum FD used events to be above `HIGH_FD_OFFSET`.
    useful for systems with limitations on the FD count and values */
#define ANET_ACCEL_USE_HIGH_FD_ENV_VAR ("ANET_ACCEL_USE_HIGH_FD")

/* Force anet_accel15m partial cluster layout bitmap (which clusters are activated) */
#define FORCE_LAYOUT_INTERNAL_ENV_VAR ("FORCE_LAYOUT_INTERNAL")

/* Set a custom value for dma-alignment. Default is PAGE_SIZE. */
#define ANET_ACCEL_CUSTOM_DMA_ALIGNMENT_ENV_VAR ("ANET_ACCEL_CUSTOM_DMA_ALIGNMENT")

/* Logger */

/* Forces flush of the logger to file on every trace, instead of the default (warnings and above) */
#define ANET_ACCEL_RT_LOGGER_FLUSH_EVERY_PRINT_ENV_VAR ("ANET_ACCEL_RT_LOGGER_FLUSH_EVERY_PRINT")

/* If set, AnetAccelRTLogger would add a sink to syslog.
    Required for getting all relevant H10 logs in one place, including logs from other sub-systems */
#define ANET_ACCEL_RT_LOGGER_PRINT_TO_SYSLOG_ENV_VAR ("ANET_ACCEL_PRINT_TO_SYSLOG")
#define ANET_ACCEL_RT_LOGGER_PRINT_TO_SYSLOG_ENV_VAR_VALUE ("1")


/* Inference */

/* Disables the hrt-multiplexer */
#define DISABLE_MULTIPLEXER_ENV_VAR ("ANET_ACCEL_DISABLE_MULTIPLEXER_INTERNAL")

/* Disable scheduler Idle optimization */
#define ANET_ACCEL_ENABLE_IDLE_OPT_ENV_VAR ("ANET_ACCEL_ENABLE_IDLE_OPT")


/* Model configuration */

/* If set - Action list will be sent to Firmware SRAM over DDR unrelated to the size of the action list
    (Otherwise - DDR will only be used if infinite action list is needed) */
#define DDR_ACTION_LIST_ENV_VAR ("ANET_ACCEL_DDR_ACTION_LIST")
#define DDR_ACTION_LIST_ENV_VAR_VALUE ("1")

/* Forces using descriptor-lists instead of CCB for config-channels on h1x devices */
#define ANET_ACCEL_FORCE_CONF_CHANNEL_OVER_DESC_ENV_VAR ("ANET_ACCEL_FORCE_CONF_CHANNEL_OVER_DESC")

/* Forces using descriptor-lists instead of CCB for inter-context-channels on h1x devices */
#define ANET_ACCEL_FORCE_INFER_CONTEXT_CHANNEL_OVER_DESC_ENV_VAR ("ANET_ACCEL_FORCE_INFER_CONTEXT_CHANNEL_OVER_DESC")

/* Determines the size of each mapped buffer into which the ccws section will be split to.
    Relevant only when the aligned_ccws feature is enbabled */
#define ANET_ACCEL_ALIGNED_CCWS_MAPPED_BUFFER_SIZE_ENV_VAR ("ANET_ACCEL_ALIGNED_CCWS_MAPPED_BUFFER_SIZE")
#define ANET_ACCEL_ALIGNED_CCWS_MAPPED_BUFFER_SIZE (2 * 1024 * 1024)

/* Disables the aligned ccws feature - in case this env var is set, the aligned_ccws feature won't be used.
    Instead - we will alocate aligned config buffers and will copy the CCWs to them */
#define ANET_ACCEL_DISABLE_ALIGNED_CCWS_ENV_VAR ("ANET_ACCEL_DISABLE_ALIGNED_CCWS")

/* Sets the default power-mode of the ConfiguredNetworkGroups to `ANET_ACCEL_POWER_MODE_ULTRA_PERFORMANCE` */
#define FORCE_POWER_MODE_ULTRA_PERFORMANCE_ENV_VAR ("FORCE_POWER_MODE_ULTRA_PERFORMANCE")

/* Set HW infer Tool to use CCB for Boundary Channels*/
#define ANET_ACCEL_HW_INFER_BOUNDARY_CHANNELS_OVER_CCB_ENV_VAR ("ANET_ACCEL_HW_INFER_BOUNDARY_CHANNELS_OVER_CCB")

/* Disable DDR-portal layers to use SRAM as optimization (Pluto only). */
#define ANET_ACCEL_HW_INFER_DISABLE_DDR_PORTALS_OVER_SRAM_ENV_VAR ("ANET_ACCEL_HW_DISABLE_DDR_PORTALS_OVER_SRAM")

/* Disables the post process operations on HEFs that have it - AnetAccel10 only! */
#define ANET_ACCEL_DISABLE_PP_ENV_VAR ("ANET_ACCEL_DISABLE_PP")

/* Sets log level for the syslog sink - relevant for H10 usage. valid values: debug, info, warning, error, critical */
#define ANET_ACCEL_RT_SYSLOG_LOGGER_LEVEL_ENV_VAR ("ANET_ACCEL_RT_SYSLOG_LOGGER_LEVEL")

} /* namespace anet_accel_rt */

#endif /* ANET_ACCEL_INTERNAL_ENV_VARS_HPP_ */
