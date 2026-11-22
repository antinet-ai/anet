/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file memory_requirements_command.hpp
 * @brief Command that prints memory requirements for running models
 **/

#ifndef _ANET_ACCEL_memory_requirements_command_HPP_
#define _ANET_ACCEL_memory_requirements_command_HPP_

#include "command.hpp"

class MemoryRequirementsCommand : public Command {
public:
    explicit MemoryRequirementsCommand(CLI::App &parent_app);

    virtual anet_accel_status execute() override;
};

#endif /* _ANET_ACCEL_memory_requirements_command_HPP_ */
