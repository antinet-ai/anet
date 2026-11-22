/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file fw_update_command.hpp
 * @brief Update fw on anet_accel device with flash
 **/

#ifndef _ANET_ACCEL_FW_UPDATE_COMMAND_COMMAND_HPP_
#define _ANET_ACCEL_FW_UPDATE_COMMAND_COMMAND_HPP_

#include "anet_accel_rtcli.hpp"
#include "command.hpp"

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/device.hpp"
#include "anet_accel/buffer.hpp"
#include "CLI/CLI.hpp"


class FwUpdateCommand : public DeviceCommand {
public:
    explicit FwUpdateCommand(CLI::App &parent_app);

protected:
    virtual anet_accel_status execute_on_device(Device &device) override;

private:
    std::string m_firmware_path;
    bool m_skip_reset;
};

#endif /* _ANET_ACCEL_FW_UPDATE_COMMAND_COMMAND_HPP_ */
