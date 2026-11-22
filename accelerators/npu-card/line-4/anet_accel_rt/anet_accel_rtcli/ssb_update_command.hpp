/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file ssb_update_command.hpp
 * @brief Update second stage boot on anet_accel device with flash
 **/

#ifndef _ANET_ACCEL_RTCLI_SSB_UPDATE_COMMAND_HPP_
#define _ANET_ACCEL_RTCLI_SSB_UPDATE_COMMAND_HPP_

#include "anet_accel_rtcli.hpp"
#include "command.hpp"

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/device.hpp"
#include "anet_accel/buffer.hpp"
#include "CLI/CLI.hpp"


class SSBUpdateCommand : public DeviceCommand {
public:
    explicit SSBUpdateCommand(CLI::App &parent_app);

protected:
    virtual anet_accel_status execute_on_device(Device &device) override;

private:
    std::string m_second_stage_path;
};

#endif /* _ANET_ACCEL_RTCLI_SSB_UPDATE_COMMAND_HPP_ */
