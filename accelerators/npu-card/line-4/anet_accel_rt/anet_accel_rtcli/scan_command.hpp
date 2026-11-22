/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file scan_command.hpp
 * @brief Scan anet_accel devices
 **/

#ifndef _ANET_ACCEL_SCAN_COMMAND_HPP_
#define _ANET_ACCEL_SCAN_COMMAND_HPP_

#include "anet_accel_rtcli.hpp"
#include "command.hpp"
#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/device.hpp"
#include "CLI/CLI.hpp"


class ScanSubcommand final : public Command {
public:
    explicit ScanSubcommand(CLI::App &parent_app);
    anet_accel_status execute() override;

    static Expected<std::vector<std::string>> scan_ethernet(const std::string &interface_ip_addr,
        const std::string &interface_name);

private:
    // Scans any system device
    anet_accel_status scan();

    // Ethernet scan options
    std::string m_interface_ip_addr;
    std::string m_interface_name;
};

#endif /* _ANET_ACCEL_SCAN_COMMAND_HPP_ */