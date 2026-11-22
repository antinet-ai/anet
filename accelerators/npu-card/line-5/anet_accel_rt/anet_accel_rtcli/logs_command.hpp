/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file logs_command.hpp
 * @brief Prints the device logs to stdout in a loop.
 **/

#ifndef _ANET_ACCEL_LOGS_COMMAND_HPP_
#define _ANET_ACCEL_LOGS_COMMAND_HPP_

#include "anet_accel_rtcli.hpp"
#include "command.hpp"

class LogsCommand : public Command {
public:
    explicit LogsCommand(CLI::App &parent_app);

protected:
    virtual anet_accel_status execute() override;

private:
    anet_accel_status execute_on_device(Device &device);
    anet_accel_status read_log(Device &device);

    anet_accel_device_params m_device_params;
    anet_accel_log_type_t m_log_type;
    bool m_should_follow;
    bool m_should_clear;
};

#endif /* _ANET_ACCEL_LOGS_COMMAND_HPP_ */
