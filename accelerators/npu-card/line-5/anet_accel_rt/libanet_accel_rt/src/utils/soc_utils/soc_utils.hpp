/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file soc_utils.hpp
 * @brief SOC related utilities.
 **/

#ifndef _ANET_ACCEL_SOC_UTILS_HPP_
#define _ANET_ACCEL_SOC_UTILS_HPP_

#include "anet_accel/expected.hpp"
#include "anet_accel/anet_accel_rt.h"

namespace anet_accel_rt
{
namespace soc_utils
{

// valid partial cluster layouts for AnetAccel15M
#define PARTIAL_CLUSTERS_LAYOUT_BITMAP__ANET_ACCEL15M_0 ((0x1 << 1) | (0x1 << 2) | (0x1 << 3))
#define PARTIAL_CLUSTERS_LAYOUT_BITMAP__ANET_ACCEL15M_1 ((0x1 << 0) | (0x1 << 2) | (0x1 << 3))
#define PARTIAL_CLUSTERS_LAYOUT_BITMAP__ANET_ACCEL15M_2 ((0x1 << 0) | (0x1 << 1) | (0x1 << 4))

// Default is all clusters are enabled
#define PARTIAL_CLUSTERS_LAYOUT_BITMAP__ANET_ACCEL15_DEFAULT ((0x1 << 0) | (0x1 << 1) | (0x1 << 2) | (0x1 << 3) | (0x1 << 4))

Expected<anet_accel_device_architecture_t> get_device_architecture();
Expected<uint32_t> get_partial_clusters_layout_bitmap(anet_accel_device_architecture_t dev_arch);

} // namespace soc_utils
} // namespace anet_accel_rt

#endif /* _ANET_ACCEL_SOC_UTILS_HPP_ */
