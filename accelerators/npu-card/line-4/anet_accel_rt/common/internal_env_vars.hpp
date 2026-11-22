/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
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

/* Service, hrpc-server, comunication */

/* Changes the default address for grpc communication. used for the service-over-ip feature */
#define ANET_ACCEL_RT_SERVICE_ADDRESS_ENV_VAR ("ANET_ACCEL_RT_SERVICE_ADDRESS")

/* Indicates to the AnetAccelRT gRPC Service whether to use shared memory for the tesnors data.
    Note: Cannot be used for service-over-ip */
#define ANET_ACCEL_SERVICE_SHARED_MEMORY_ENV_VAR ("ANET_ACCEL_SERVICE_SHARED_MEMORY_OFF")
#define ANET_ACCEL_SERVICE_SHARED_MEMORY_OFF "1"

/* Forces the client to use socket-based communication on a specific address. if not set, socket communicaiton wont be used. */
#define ANET_ACCEL_SOCKET_COM_ADDR_CLIENT_ENV_VAR ("ANET_ACCEL_SOCKET_COM_ADDR_CLIENT")

/* Forces the hrpc-server to use socket-based communication on a specific address. if not set, socket communicaiton wont be used. */
#define ANET_ACCEL_SOCKET_COM_ADDR_SERVER_ENV_VAR ("ANET_ACCEL_SOCKET_COM_ADDR_SERVER")

/* Forces AnetAccel session based on socket to use a specific device. This env var should be set to the iface name (i.e eth0)  */
#define ANET_ACCEL_SOCKET_BIND_TO_INTERFACE_ENV_VAR ("ANET_ACCEL_SOCKET_BIND_TO_INTERFACE")

/* ANET_ACCEL_SOCKET_COM_ADDR_CLIENT_ENV_VAR and ANET_ACCEL_SOCKET_COM_ADDR_SERVER_ENV_VAR can be set to either <ip> ("X.X.X.X"),
    or to ANET_ACCEL_SOCKET_COM_ADDR_UNIX_SOCKET which forces working with unix-socket*/
#define ANET_ACCEL_SOCKET_COM_ADDR_UNIX_SOCKET ("localhost")

/* Overrides hRPC/gRPC requests timeout. value in seconds */
#define ANET_ACCEL_REQUEST_TIMEOUT_SECONDS ("ANET_ACCEL_REQUEST_TIMEOUT_SECONDS")

/* General */

/* Defines whether the offset of the kv cache will be updated automatically or not.
    can be set to either ANET_ACCEL_RT_AUTO_UPDATE_CACHE_OFFSET_ENV_VAR_DEFAULT or
    ANET_ACCEL_RT_AUTO_UPDATE_CACHE_OFFSET_ENV_VAR_DISABLED, or to a numeric value defining the offset update value in entries`*/
#define ANET_ACCEL_RT_AUTO_UPDATE_CACHE_OFFSET_ENV_VAR ("ANET_ACCEL_RT_AUTO_UPDATE_CACHE_OFFSET")
#define ANET_ACCEL_RT_AUTO_UPDATE_CACHE_OFFSET_ENV_VAR_DEFAULT ("default")
#define ANET_ACCEL_RT_AUTO_UPDATE_CACHE_OFFSET_ENV_VAR_DISABLED ("disabled")

/* Corresponds to CacheManager::update_cache_offset(check_snapshots, require_changes) */
#define ANET_ACCEL_RT_CHECK_CACHE_UPDATE_ENV_VAR ("ANET_ACCEL_RT_CHECK_CACHE_UPDATE")
#define ANET_ACCEL_RT_REQUIRE_CACHE_CHANGES_ENV_VAR ("ANET_ACCEL_RT_REQUIRE_CACHE_CHANGES")

/* Used for the internal CLI mode `measure-nnc-performance` */
#define ANET_ACCEL_CONFIGURE_FOR_HW_INFER_ENV_VAR ("ANET_ACCEL_CONFIGURE_FOR_HW_INFER")

/* Disable context switch intermediate buffer reuse (naive plan) */
#define ANET_ACCEL_FORCE_NAIVE_PER_BUFFER_TYPE_ALOCATION_ENV_VAR ("ANET_ACCEL_FORCE_NAIVE_PER_BUFFER_TYPE_ALOCATION")

/* forces the minimum FD used events to be above `HIGH_FD_OFFSET`.
    useful for systems with limitations on the FD count and values */
#define ANET_ACCEL_USE_HIGH_FD_ENV_VAR ("ANET_ACCEL_USE_HIGH_FD")

/* Force anet_accel15m partial cluster layout bitmap (which clusters are activated) */
#define FORCE_LAYOUT_INTERNAL_ENV_VAR ("FORCE_LAYOUT_INTERNAL")


/* Logger */

/* Forces flush of the logger to file on every trace, instead of the default (warnings and above) */
#define ANET_ACCEL_RT_LOGGER_FLUSH_EVERY_PRINT_ENV_VAR ("ANET_ACCEL_RT_LOGGER_FLUSH_EVERY_PRINT")

/* Force QNX Driver logs to be flushed to specific file - or if left undefined - to stderr */
#define ANET_ACCEL_QNX_DRIVER_LOG_STDERR_ENV_VAR ("ANET_ACCEL_QNX_DRIVER_LOG_STDERR")


/* Inference */

/* Disables the hrt-multiplexer */
#define DISABLE_MULTIPLEXER_ENV_VAR ("ANET_ACCEL_DISABLE_MULTIPLEXER_INTERNAL")

/* Disable scheduler Idle optimization */
#define ANET_ACCEL_DISABLE_IDLE_OPT_ENV_VAR ("ANET_ACCEL_DISABLE_IDLE_OPT")


/* Model configuration */

/* If not set, anet_accel_rt will try to use default desc-size, and only then fallback to larger desc-sizes */
#define ANET_ACCEL_LEGACY_BOUNDARY_CHANNEL_PAGE_SIZE_ENV_VAR ("ANET_ACCEL_LEGACY_BOUNDARY_CHANNEL_PAGE_SIZE")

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

/* Forces copying the hef file content to a mapped buffer before configuring it's network groups.
    When working with Hef as a file, we need this copy in order to work with the aligned ccws feature */
#define ANET_ACCEL_COPY_HEF_CONTENT_TO_A_MAPPED_BUFFER_PRE_CONFIGURE_ENV_VAR ("ANET_ACCEL_COPY_HEF_CONTENT_TO_A_MAPPED_BUFFER_PRE_CONFIGURE")

/* Disables the aligned ccws feature - in case this env var is set, the aligned_ccws feature won't be used.
    Instead - we will alocate aligned config buffers and will copy the CCWs to them */
#define ANET_ACCEL_DISABLE_ALIGNED_CCWS_ENV_VAR ("ANET_ACCEL_DISABLE_ALIGNED_CCWS")

/* Forces using descriptor-lists instead of CCB for ddr-channels on h1x devices */
#define ANET_ACCEL_FORCE_DDR_CHANNEL_OVER_CCB_ENV_VAR ("ANET_ACCEL_FORCE_DDR_CHANNEL_OVER_CCB")

/* Sets the default power-mode of the ConfiguredNetworkGroups to `ANET_ACCEL_POWER_MODE_ULTRA_PERFORMANCE` */
#define FORCE_POWER_MODE_ULTRA_PERFORMANCE_ENV_VAR ("FORCE_POWER_MODE_ULTRA_PERFORMANCE")

/* Set HW infer Tool to use CCB for Boundary Channels*/
#define ANET_ACCEL_HW_INFER_BOUNDARY_CHANNELS_OVER_CCB_ENV_VAR ("ANET_ACCEL_HW_INFER_BOUNDARY_CHANNELS_OVER_CCB")

} /* namespace anet_accel_rt */

#endif /* ANET_ACCEL_INTERNAL_ENV_VARS_HPP_ */