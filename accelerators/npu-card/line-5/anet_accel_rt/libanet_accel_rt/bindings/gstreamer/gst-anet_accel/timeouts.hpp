#ifndef _GST_ANET_ACCEL_TIMEOUTS_HPP_
#define _GST_ANET_ACCEL_TIMEOUTS_HPP_

#include <chrono>
#include <cstdint>

// --- Scheduler ---
constexpr uint32_t ANET_ACCEL_DEFAULT_SCHEDULER_TIMEOUT_MS = 0;

// --- Async infer ---
constexpr std::chrono::milliseconds WAIT_FOR_ASYNC_READY_TIMEOUT(10000);

#endif /* _GST_ANET_ACCEL_TIMEOUTS_HPP_ */
