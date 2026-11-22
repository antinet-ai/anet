/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file process.cpp
 * @brief Process wrapper for Windows
 **/

#include "common/process.hpp"
#include "anet_accel/anet_accel_rt.h"
#include "common/utils.hpp"

namespace anet_accel_rt
{

Expected<std::pair<int32_t, std::string>> Process::create_and_wait_for_output(const std::string &command_line, uint32_t max_output_size)
{
    // TODO: Add windows impl (HRT-2510)
    command_line;
    max_output_size;
    return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED);
}

} /* namespace anet_accel_rt */
