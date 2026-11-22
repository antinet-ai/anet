/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file timeouts.hpp
 * @brief Centralized timeout and retry constants for AnetAccelRT userspace components
 **/

#ifndef _ANET_ACCEL_TIMEOUTS_HPP_
#define _ANET_ACCEL_TIMEOUTS_HPP_

#include "anet_accel/anet_accel_rt_common.hpp"

#include <chrono>
#include <cstddef>

namespace anet_accel_rt {

// --- VDMA device ---
constexpr std::chrono::milliseconds VDMA_DEVICE_CONTROL_TIMEOUT(ANET_ACCEL_EMU_SELECT(1000, 50000));

// --- hRPC ---
constexpr std::chrono::milliseconds HRPC_REQUEST_TIMEOUT(
    ANET_ACCEL_EMU_SELECT(std::chrono::seconds(10), std::chrono::seconds(5000)));

// --- Server ---
constexpr std::chrono::milliseconds SERVER_WAIT_FOR_VDEVICE_TIMEOUT(
    ANET_ACCEL_EMU_SELECT(std::chrono::seconds(5), std::chrono::seconds(5000)));
constexpr std::chrono::milliseconds SERVER_KV_CACHE_RELEASE_TIMEOUT(
    ANET_ACCEL_EMU_SELECT(std::chrono::seconds(5), std::chrono::seconds(5000)));

// --- CLI ---
constexpr uint32_t ANET_ACCEL_RTCLI_DEFAULT_VSTREAM_TIMEOUT_MS =
    ANET_ACCEL_EMU_SELECT(ANET_ACCEL_DEFAULT_VSTREAM_TIMEOUT_MS, ANET_ACCEL_DEFAULT_VSTREAM_TIMEOUT_MS * 100);
constexpr std::chrono::milliseconds ANET_ACCEL_RTCLI_DEFAULT_TIMEOUT(ANET_ACCEL_RTCLI_DEFAULT_VSTREAM_TIMEOUT_MS);

// --- PCIe Tunnel ---
constexpr std::chrono::milliseconds PCIE_TUNNEL_TIMEOUT(
    ANET_ACCEL_EMU_SELECT(std::chrono::seconds(10), std::chrono::seconds(300)));

// --- Scheduler ---
constexpr std::chrono::milliseconds DEFAULT_SCHEDULER_TIMEOUT(0);

// --- Pipeline ---
constexpr std::chrono::milliseconds BUFFER_POOL_DEFAULT_QUEUE_TIMEOUT(10000);

// --- Infer model ---
constexpr std::chrono::milliseconds WAIT_FOR_ASYNC_IN_DTOR_TIMEOUT(10000);

// --- GenAI / Configure ---
constexpr std::chrono::minutes CCWS_READY_TIMEOUT(6);

// --- GenAI / Session ---
constexpr static const std::chrono::seconds LONG_TIMEOUT = std::chrono::minutes(6);

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_TIMEOUTS_HPP_ */
