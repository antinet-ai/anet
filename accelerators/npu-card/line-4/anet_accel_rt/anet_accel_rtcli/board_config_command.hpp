/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file board_config_command.hpp
 * @brief Firmware configuration command.
 **/

#ifndef _ANET_ACCEL_BOARD_CONFIG_COMMAND_HPP_
#define _ANET_ACCEL_BOARD_CONFIG_COMMAND_HPP_

#include "anet_accel_rtcli.hpp"
#include "command.hpp"

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/device.hpp"
#include "CLI/CLI.hpp"

class BoardConfigReadSubcommand final : public DeviceCommand {
public:
    explicit BoardConfigReadSubcommand(CLI::App &parent_app);

protected:
    virtual anet_accel_status execute_on_device(Device &device) override;

private:
    std::string m_output_file_path;
};

class BoardConfigWriteSubcommand final : public DeviceCommand {
public:
    explicit BoardConfigWriteSubcommand(CLI::App &parent_app);

protected:
    virtual anet_accel_status execute_on_device(Device &device) override;

private:
    std::string m_input_file_path;
};

class BoardConfigCommand final : public ContainerCommand {
public:
    explicit BoardConfigCommand(CLI::App &parent_app);
};

#endif /* _ANET_ACCEL_BOARD_CONFIG_COMMAND_HPP_ */