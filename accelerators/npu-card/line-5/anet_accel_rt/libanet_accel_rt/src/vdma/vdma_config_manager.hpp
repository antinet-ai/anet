/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file vdma_config_manager.hpp
 * @brief Manager of HEF parsing and vdma-core-op resources for Pcie devices (both single and multi context)
 *
 **/

#ifndef ANET_ACCEL_VDMA_CONFIG_MANAGER_HPP_
#define ANET_ACCEL_VDMA_CONFIG_MANAGER_HPP_

#include "anet_accel/anet_accel_rt.h"

#include "common/utils.hpp"

#include "vdma/vdma_config_core_op.hpp"


namespace anet_accel_rt
{

class VdmaConfigManager final
{
public:
    VdmaConfigManager() = delete;

    static anet_accel_status set_core_op(const std::string &device_id, std::shared_ptr<VdmaConfigCoreOp> current,
        std::shared_ptr<VdmaConfigCoreOp> next, uint16_t batch_size);
    static anet_accel_status deactivate_core_op(std::shared_ptr<VdmaConfigCoreOp> current_active_core_op);

private:
    static anet_accel_status set_state_machine(std::shared_ptr<VdmaConfigCoreOp> current,
        std::shared_ptr<VdmaConfigCoreOp> next, uint16_t batch_size);

    static anet_accel_status switch_core_op(std::shared_ptr<VdmaConfigCoreOp> current,
        std::shared_ptr<VdmaConfigCoreOp> next, uint16_t batch_size);
    static anet_accel_status fast_batch_switch(std::shared_ptr<VdmaConfigCoreOp> current, uint16_t batch_size);
};

} /* namespace anet_accel_rt */

#endif /* ANET_ACCEL_VDMA_CONFIG_MANAGER_HPP_ */
