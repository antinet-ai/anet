/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file mon_command.hpp
 * @brief Monitor command - dispatches to the appropriate monitor implementation
 **/

#ifndef _ANET_ACCEL_MON_COMMAND_HPP_
#define _ANET_ACCEL_MON_COMMAND_HPP_

#include "anet_accel/anet_accel_rt.h"

#include "anet_accel_rtcli.hpp"
#include "command.hpp"

#include "CLI/CLI.hpp"

namespace anet_accel_rt
{

class MonCommand : public Command
{
public:
    explicit MonCommand(CLI::App &parent_app);

    virtual anet_accel_status execute() override;

private:
    bool m_verbose;
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_MON_COMMAND_HPP_ */
