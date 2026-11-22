/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file mon_command.hpp
 * @brief Monitor of networks - Presents information about the running networks
 **/

#ifndef _ANET_ACCEL_MON_COMMAND_HPP_
#define _ANET_ACCEL_MON_COMMAND_HPP_

#include "anet_accel/anet_accel_rt.h"

#include "anet_accel_rtcli.hpp"
#include "command.hpp"
#include "utils/profiler/monitor_handler.hpp"
#include "common/runtime_statistics_internal.hpp"

#include "CLI/CLI.hpp"

namespace anet_accel_rt
{

class MonCommand : public Command
{
public:
    explicit MonCommand(CLI::App &parent_app);

    virtual anet_accel_status execute() override;

private:
    anet_accel_status run_monitor();
    anet_accel_status print_tables(const std::vector<ProtoMon> &mon_messages, uint32_t terminal_line_width);
    void add_devices_info_header(std::ostream &buffer);
    void add_networks_info_header(std::ostream &buffer);
    void add_frames_header(std::ostream &buffer);
    void add_devices_info_table(const ProtoMon &mon_message, std::ostream &buffer);
    void add_networks_info_table(const ProtoMon &mon_message, std::ostream &buffer);
    anet_accel_status print_frames_table(const ProtoMon &mon_message, std::ostream &buffer);
    anet_accel_status run_in_alternative_terminal();
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_MON_COMMAND_HPP_ */

