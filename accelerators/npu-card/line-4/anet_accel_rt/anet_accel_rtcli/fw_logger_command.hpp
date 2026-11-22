/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file fw_logger_command.hpp
 * @brief Write fw log to output file
 **/

#ifndef _ANET_ACCEL_FW_LOGGER_COMMAND_COMMAND_HPP_
#define _ANET_ACCEL_FW_LOGGER_COMMAND_COMMAND_HPP_

#include "anet_accel_rtcli.hpp"
#include "command.hpp"

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/device.hpp"
#include "anet_accel/buffer.hpp"
#include "CLI/CLI.hpp"


class FwLoggerCommand : public DeviceCommand {
public:
    explicit FwLoggerCommand(CLI::App &parent_app);

protected:
    virtual void pre_execute() override;
    virtual anet_accel_status execute_on_device(Device &device) override;

private:
    std::string m_output_file;
    bool m_should_overwrite;
    bool m_stdout;
    bool m_continuos;

    anet_accel_status write_logs(Device &device, std::ostream *os, anet_accel_cpu_id_t cpu_id);
};

#endif /* _ANET_ACCEL_FW_LOGGER_COMMAND_COMMAND_HPP_ */
