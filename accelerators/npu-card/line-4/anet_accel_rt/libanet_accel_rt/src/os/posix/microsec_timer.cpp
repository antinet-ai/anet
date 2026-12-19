/**
 * @file timer.cpp
 * @brief Timer wrapper for Unix
 **/

#include "os/microsec_timer.hpp"
#include <thread>
#include <chrono>

namespace anet_accel_rt
{

void MicrosecTimer::sleep(uint64_t microsecs)
{
    std::this_thread::sleep_for(std::chrono::microseconds(microsecs));
}

} /* namespace anet_accel_rt */
