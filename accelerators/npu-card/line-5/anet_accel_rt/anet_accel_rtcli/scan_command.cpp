/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file scan_command.cpp
 * @brief Scan anet_accel devices
 **/
#include "scan_command.hpp"
#include "anet_accel_rtcli.hpp"
#include "common/socket.hpp"

#include <iostream>


ScanSubcommand::ScanSubcommand(CLI::App &parent_app) :
    Command(parent_app.add_subcommand("scan", "Shows all available devices"))
{}

anet_accel_status ScanSubcommand::execute()
{
    return scan();
}

anet_accel_status ScanSubcommand::scan()
{
    TRY(const auto device_ids, Device::scan());
    if (device_ids.size() == 0) {
        std::cout << "AnetAccel devices not found" << std::endl;
    }
    else {
        std::cout << "AnetAccel Devices:" << std::endl;
        for (const auto &device_id : device_ids) {
            std::cout << "[-] Device: " << device_id << std::endl;
        }
    }

    return ANET_ACCEL_SUCCESS;
}
