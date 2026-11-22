/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file resource_manager_builder.hpp
 * @brief Builds a ResourcesManager object for the given CoreOp.
 **/

#ifndef _ANET_ACCEL_RESOURCE_MANAGER_BUILDER_HPP_
#define _ANET_ACCEL_RESOURCE_MANAGER_BUILDER_HPP_

#include "core_op/resource_manager/resource_manager.hpp"
#include "core_op/resource_manager/cache_manager.hpp"


namespace anet_accel_rt
{

class Reader;
class ResourcesManagerBuilder final {
public:
    ResourcesManagerBuilder() = delete;

    static Expected<std::shared_ptr<ResourcesManager>> build(uint8_t net_group_index, VdmaDevice &device,
        AnetAccelRTDriver &driver, CacheManagerPtr cache_manager, const ConfigureNetworkParams &config_params,
        std::shared_ptr<CoreOpMetadata> core_op, const HEFHwArch &hw_arch, const Hef &hef);

    static anet_accel_status prepare_aligned_ccws_resources(const Hef &hef, ResourcesManager &resources_manager, AnetAccelRTDriver &driver);

};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_RESOURCE_MANAGER_BUILDER_HPP_ */
